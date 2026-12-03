"""Decay sweep job — applies Ebbinghaus decay and garbage-collects dead memories.

Runs daily at 3 AM. For each memory type, computes current retention,
transitions memories between states (active -> dormant -> fading -> GC),
and archives memories below the GC threshold to S3 before deleting them.

If a memory store is attached, this job assumes the store expires episodic
memories itself — an assumption inherited from mem0's expiration_date TTL
that the Qdrant memory store does NOT satisfy, which is why main.py wires
`qdrant=` in directly instead — and only sweeps PostgreSQL metadata.
Semantic/procedural memories are long-lived or immutable.
"""

import logging
from datetime import datetime

from agent7.engines.decay_engine import MemoryDecayEngine
from agent7.stores.archive_store import ArchiveStore
from agent7.stores.postgres_store import PostgresStore

logger = logging.getLogger(__name__)


class DecaySweepJob:
    """Applies memory decay and garbage-collects faded memories."""

    def __init__(
        self,
        postgres: PostgresStore,
        archive: ArchiveStore,
        qdrant=None,
        memory_store=None,
    ):
        self.qdrant = qdrant
        self.postgres = postgres
        self.archive = archive
        self.memory = memory_store
        self.decay = MemoryDecayEngine()

    async def run(self) -> dict:
        """Sweep all memory types, decay, and GC."""
        total_decayed = 0
        total_archived = 0

        # Sweep episodic memories from PostgreSQL (both modes use this)
        ep_result = await self._sweep_episodic()
        total_decayed += ep_result["decayed"]
        total_archived += ep_result["archived"]

        if self.memory and self.memory.is_available:
            # Memory-store mode: assumes the store expires episodic memories
            # itself (inherited from mem0's expiration_date TTL). Semantic/
            # procedural memories are long-lived or immutable. No Qdrant sweep.
            pass
        elif self.qdrant:
            # Legacy: sweep Qdrant collections
            for collection in ["episodic", "semantic", "procedural"]:
                vc_result = await self._sweep_qdrant_collection(collection)
                total_decayed += vc_result["decayed"]
                total_archived += vc_result["archived"]

        return {
            "total_decayed": total_decayed,
            "total_archived": total_archived,
        }

    async def _sweep_episodic(self) -> dict:
        """Decay and GC episodic memories stored in PostgreSQL."""
        decayed = 0
        archived = 0

        # Get all episodic memories
        async with self.postgres.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT episode_id, user_id, importance_score, created_at,
                       last_accessed, access_count, decay_rate
                FROM episodic_memories
                WHERE consolidated_into IS NULL
                """
            )

        for row in rows:
            retention = self.decay.compute_retention(
                memory_type="episodic",
                importance_score=row["importance_score"],
                created_at=row["created_at"],
                last_accessed=row.get("last_accessed"),
                access_count=row.get("access_count", 0),
                custom_decay_rate=row.get("decay_rate"),
            )

            state = self.decay.get_memory_state(retention)

            if state == "gc_candidate":
                # Archive to S3 before deleting
                memory_data = dict(row)
                memory_data["retention_at_gc"] = retention
                memory_data["gc_timestamp"] = datetime.utcnow().isoformat()

                # Convert datetimes for JSON serialization
                for key in ["created_at", "last_accessed"]:
                    if memory_data.get(key):
                        memory_data[key] = memory_data[key].isoformat()

                await self.archive.archive(
                    "episodic", row["episode_id"], memory_data
                )

                # Delete from memory backend (if available)
                if self.memory and self.memory.is_available:
                    try:
                        # Search for the corresponding memory by episode_id
                        hits = await self.memory.search_user_memory(
                            user_id=row.get("user_id", "default"),
                            query=row["episode_id"],
                            memory_type="episodic_memory",
                            limit=1,
                            rerank=False,
                            include_org=False,
                        )
                        for hit in hits:
                            await self.memory.delete(hit["id"])
                    except Exception:
                        pass  # Best-effort cleanup
                elif self.qdrant is not None:
                    try:
                        await self.qdrant.delete("episodic", row["episode_id"])
                    except Exception:
                        pass  # May not exist in Qdrant

                # Audit the GC
                await self.postgres.log_memory_audit(
                    memory_type="episodic",
                    memory_id=row["episode_id"],
                    action="garbage_collected",
                    reason=f"Retention={retention:.3f}, state={state}",
                )

                archived += 1
            elif state in ("dormant", "fading"):
                decayed += 1

        return {"decayed": decayed, "archived": archived}

    async def _sweep_qdrant_collection(self, collection: str) -> dict:
        """Decay check on Qdrant-stored vectors."""
        decayed = 0
        archived = 0

        points = await self.qdrant.scroll_all(collection, limit=5000)

        for point in points:
            payload = point["payload"]

            # Parse timestamps from payload. QdrantMemoryStore writes
            # `created_at`; without it here nothing ever decayed.
            created_str = (
                payload.get("timestamp")
                or payload.get("first_learned")
                or payload.get("created_at")
            )
            if not created_str:
                continue

            try:
                created_at = datetime.fromisoformat(created_str)
            except (ValueError, TypeError):
                continue

            retention = self.decay.compute_retention(
                memory_type=collection,
                importance_score=payload.get("importance_score", 0.5),
                created_at=created_at,
                last_accessed=None,
                access_count=payload.get("access_count", 0),
                confirmation_count=payload.get("confirmation_count", 0),
            )

            state = self.decay.get_memory_state(retention)

            if state == "gc_candidate":
                await self.archive.archive(collection, point["id"], payload)
                await self.qdrant.delete(collection, point["id"])

                await self.postgres.log_memory_audit(
                    memory_type=collection,
                    memory_id=point["id"],
                    action="garbage_collected",
                    reason=f"Retention={retention:.3f}",
                )
                archived += 1

            elif state in ("dormant", "fading"):
                decayed += 1

        return {"decayed": decayed, "archived": archived}
