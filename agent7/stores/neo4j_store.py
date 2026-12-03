"""Neo4j store — knowledge graph for semantic facts (L3), meta-memory (L5), org model."""

from __future__ import annotations

from neo4j import AsyncGraphDatabase

from agent7.models.meta import MetaMemoryEntry
from agent7.models.semantic import SemanticFact
from agent7.models.user import UserProfile


class Neo4jStore:
    """Manages the Neo4j knowledge graph for Agent 7."""

    def __init__(self, uri: str, user: str, password: str):
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self):
        await self.driver.close()

    async def ensure_schema(self) -> None:
        """Create constraints and indexes."""
        queries = [
            "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (p:Person) REQUIRE p.person_id IS UNIQUE",
            "CREATE CONSTRAINT project_id IF NOT EXISTS FOR (p:Project) REQUIRE p.project_id IS UNIQUE",
            "CREATE CONSTRAINT team_id IF NOT EXISTS FOR (t:Team) REQUIRE t.team_id IS UNIQUE",
            "CREATE CONSTRAINT fact_id IF NOT EXISTS FOR (f:Fact) REQUIRE f.fact_id IS UNIQUE",
            "CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE",
            "CREATE CONSTRAINT gap_id IF NOT EXISTS FOR (g:KnowledgeGap) REQUIRE g.entry_id IS UNIQUE",
        ]
        async with self.driver.session() as session:
            for query in queries:
                await session.run(query)

    # --- Semantic Facts (Layer 3) ---

    async def upsert_fact(self, fact: SemanticFact) -> None:
        """Create or update a semantic fact as a graph node + relationship."""
        async with self.driver.session() as session:
            await session.run(
                """
                MERGE (f:Fact {fact_id: $fact_id})
                SET f.subject = $subject,
                    f.predicate = $predicate,
                    f.object = $object,
                    f.category = $category,
                    f.confidence = $confidence,
                    f.first_learned = $first_learned,
                    f.last_confirmed = $last_confirmed,
                    f.confirmation_count = $confirmation_count,
                    f.contradiction_count = $contradiction_count,
                    f.is_superseded = $is_superseded,
                    f.version = $version
                """,
                fact_id=fact.fact_id,
                subject=fact.subject,
                predicate=fact.predicate,
                object=fact.object,
                category=fact.category,
                confidence=fact.confidence,
                first_learned=fact.first_learned.isoformat(),
                last_confirmed=fact.last_confirmed.isoformat(),
                confirmation_count=fact.confirmation_count,
                contradiction_count=fact.contradiction_count,
                is_superseded=fact.is_superseded,
                version=fact.version,
            )

    async def reinforce_fact(self, fact_id: str) -> None:
        """Increment confirmation count and update last_confirmed."""
        async with self.driver.session() as session:
            await session.run(
                """
                MATCH (f:Fact {fact_id: $fact_id})
                SET f.confirmation_count = f.confirmation_count + 1,
                    f.last_confirmed = datetime()
                """,
                fact_id=fact_id,
            )

    async def search_facts(
        self, subject: str | None = None, predicate: str | None = None, limit: int = 20
    ) -> list[dict]:
        """Search for facts by subject and/or predicate."""
        conditions = ["NOT f.is_superseded"]
        params: dict = {}
        if subject:
            conditions.append("toLower(f.subject) CONTAINS toLower($subject)")
            params["subject"] = subject
        if predicate:
            conditions.append("toLower(f.predicate) CONTAINS toLower($predicate)")
            params["predicate"] = predicate

        where_clause = " AND ".join(conditions)

        async with self.driver.session() as session:
            result = await session.run(
                f"""
                MATCH (f:Fact)
                WHERE {where_clause}
                RETURN f
                ORDER BY f.confidence DESC
                LIMIT $limit
                """,
                limit=limit,
                **params,
            )
            return [dict(record["f"]) async for record in result]

    async def get_facts_about_entity(self, entity_name: str, limit: int = 20) -> list[dict]:
        """Get all facts related to a specific entity."""
        async with self.driver.session() as session:
            result = await session.run(
                """
                MATCH (f:Fact)
                WHERE toLower(f.subject) CONTAINS toLower($name)
                   OR toLower(f.object) CONTAINS toLower($name)
                RETURN f
                ORDER BY f.confidence DESC
                LIMIT $limit
                """,
                name=entity_name,
                limit=limit,
            )
            return [dict(record["f"]) async for record in result]

    # --- Person / Org Model ---

    async def upsert_person(self, person: UserProfile) -> None:
        """Create or update a person node."""
        async with self.driver.session() as session:
            await session.run(
                """
                MERGE (p:Person {person_id: $user_id})
                SET p.name = $name,
                    p.email = $email,
                    p.role = $role,
                    p.department = $department,
                    p.communication_style = $style,
                    p.last_seen = datetime()
                """,
                user_id=person.user_id,
                name=person.name,
                email=person.email,
                role=person.role,
                department=person.department,
                style=person.communication_style.value,
            )

    async def get_person_context(self, name: str) -> list[dict]:
        """Get a person and their relationships."""
        async with self.driver.session() as session:
            result = await session.run(
                """
                MATCH (p:Person)
                WHERE toLower(p.name) CONTAINS toLower($name)
                OPTIONAL MATCH (p)-[r]->(related)
                RETURN p, type(r) as rel_type, labels(related)[0] as target_type,
                       related.name as target_name, properties(r) as rel_props
                LIMIT 30
                """,
                name=name,
            )
            return [dict(record) async for record in result]

    async def update_collaboration(self, person1: str, person2: str, count: int) -> None:
        """Update or create a COLLABORATES_WITH relationship."""
        async with self.driver.session() as session:
            await session.run(
                """
                MATCH (a:Person {name: $p1}), (b:Person {name: $p2})
                MERGE (a)-[r:COLLABORATES_WITH]-(b)
                SET r.frequency = $count, r.last_updated = datetime()
                """,
                p1=person1,
                p2=person2,
                count=count,
            )

    async def set_expertise(self, user_id: str, topic: str, confidence: float) -> None:
        """Set a person's expertise in a topic."""
        async with self.driver.session() as session:
            await session.run(
                """
                MATCH (p:Person {person_id: $user_id})
                MERGE (t:Topic {name: $topic})
                MERGE (p)-[r:EXPERT_IN]->(t)
                SET r.confidence = $confidence
                """,
                user_id=user_id,
                topic=topic,
                confidence=confidence,
            )

    # --- Meta-Memory (Layer 5) ---

    async def upsert_knowledge_gap(self, entry: MetaMemoryEntry) -> None:
        """Create or update a knowledge gap node."""
        async with self.driver.session() as session:
            await session.run(
                """
                MERGE (g:KnowledgeGap {entry_id: $entry_id})
                SET g.meta_type = $meta_type,
                    g.domain = $domain,
                    g.description = $description,
                    g.severity = $severity,
                    g.occurrence_count = $occurrence_count,
                    g.is_resolved = $is_resolved
                """,
                entry_id=entry.entry_id,
                meta_type=entry.meta_type.value,
                domain=entry.domain,
                description=entry.description,
                severity=entry.severity,
                occurrence_count=entry.occurrence_count,
                is_resolved=entry.is_resolved,
            )

    async def get_relevant_gaps(self, domain: str, limit: int = 5) -> list[dict]:
        """Get unresolved knowledge gaps for a domain."""
        async with self.driver.session() as session:
            result = await session.run(
                """
                MATCH (g:KnowledgeGap)
                WHERE NOT g.is_resolved
                  AND (g.domain = $domain OR g.domain = 'general')
                RETURN g
                ORDER BY g.severity DESC
                LIMIT $limit
                """,
                domain=domain,
                limit=limit,
            )
            return [dict(record["g"]) async for record in result]
