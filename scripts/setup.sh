#!/usr/bin/env bash
# Agent 7 — Local development setup script
# Installs Docker (via Homebrew), starts infrastructure, and validates connections.

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# ──────────────────────────────────────
# 1. Check / Install Homebrew
# ──────────────────────────────────────
if ! command -v brew &>/dev/null; then
    info "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Add Homebrew to PATH for Apple Silicon
    if [[ -f /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
        echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
    fi
else
    info "Homebrew already installed."
fi

# ──────────────────────────────────────
# 2. Check / Install Docker
# ──────────────────────────────────────
if ! command -v docker &>/dev/null; then
    info "Installing Docker via Homebrew (using Colima as runtime)..."
    brew install docker docker-compose colima
    info "Starting Colima (lightweight Docker runtime)..."
    colima start --cpu 2 --memory 4 --disk 20
else
    info "Docker already installed."
    # Ensure Docker daemon is running
    if ! docker info &>/dev/null; then
        if command -v colima &>/dev/null; then
            info "Starting Colima..."
            colima start --cpu 2 --memory 4 --disk 20 || true
        else
            warn "Docker is installed but daemon is not running."
            warn "Start Docker Desktop or run: colima start"
        fi
    fi
fi

# ──────────────────────────────────────
# 3. Create .env if missing
# ──────────────────────────────────────
if [[ ! -f .env ]]; then
    info "Creating .env from .env.example..."
    cp .env.example .env
    warn "Edit .env and fill in your API keys before starting the app."
else
    info ".env file exists."
fi

# ──────────────────────────────────────
# 4. Install Python dependencies
# ──────────────────────────────────────
info "Installing Python dependencies..."
python3 -m pip install --upgrade pip setuptools wheel -q
python3 -m pip install -e ".[dev,composio]" -q 2>&1 | tail -3

# ──────────────────────────────────────
# 5. Start infrastructure services
# ──────────────────────────────────────
if command -v docker &>/dev/null && docker info &>/dev/null; then
    info "Starting infrastructure services (Redis, PostgreSQL)..."
    docker compose up -d redis postgres

    info "Waiting for services to become healthy..."
    for svc in redis postgres; do
        echo -n "  Waiting for $svc..."
        for i in $(seq 1 30); do
            if docker compose ps "$svc" 2>/dev/null | grep -q "healthy"; then
                echo -e " ${GREEN}ready${NC}"
                break
            fi
            sleep 2
            echo -n "."
        done
    done
else
    warn "Docker not available — skipping infrastructure startup."
    warn "Install Docker and re-run, or start services manually."
fi

# ──────────────────────────────────────
# 6. Validate connections
# ──────────────────────────────────────
info "Running connection checks..."

python3 -c "
import asyncio, sys

async def check():
    errors = []

    # Redis
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url('redis://localhost:6379/0')
        await r.ping()
        await r.aclose()
        print('  ✓ Redis')
    except Exception as e:
        print(f'  ✗ Redis: {e}')
        errors.append('redis')

    # PostgreSQL
    try:
        import asyncpg
        conn = await asyncpg.connect('postgresql://agent7:agent7dev@localhost:5433/agent7')
        await conn.execute('SELECT 1')
        await conn.close()
        print('  ✓ PostgreSQL')
    except Exception as e:
        print(f'  ✗ PostgreSQL: {e}')
        errors.append('postgres')

    if errors:
        print(f'\n  {len(errors)} service(s) unavailable: {errors}')
        print('  Run: docker compose up -d')
    else:
        print('\n  All services connected!')

asyncio.run(check())
" 2>&1

# ──────────────────────────────────────
# 7. Run tests
# ──────────────────────────────────────
info "Running unit tests..."
python3 -m pytest tests/unit/ -q --tb=short 2>&1 | tail -5

# ──────────────────────────────────────
# Done
# ──────────────────────────────────────
echo ""
info "Setup complete!"
echo ""
echo "  Next steps:"
echo "  1. Edit .env with your API keys (AGENT7_ANTHROPIC_API_KEY, AGENT7_SLACK_BOT_TOKEN, etc.)"
echo "  2. Start the app:  python3 -m uvicorn agent7.main:app --host 0.0.0.0 --port 8080 --reload"
echo "  3. Or use Docker:  docker compose up"
echo ""
