"""Local estimate for opt-in Groq Standard scoring. No account or billing changes."""
import sqlite3
from contextlib import closing

from evals.benchmark import STANDARD_MODEL
from evals.scoring import JudgeUnavailableError

# Nanodollars per token at $0.33/$0.71 per million. Recheck Groq's model
# page before use. Reserve even a full context before making each request.
INPUT, OUTPUT = 330, 710
CONTEXT = 131_072
LIMIT = 200_000_000  # $0.20 across fast mode runs in this workspace


class JudgeBudget:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS calls (cost INTEGER NOT NULL)")

    def _write(self, reserve=None, settlement=None):
        try:
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if settlement is not None:
                    db.execute("UPDATE calls SET cost=? WHERE rowid=?", settlement)
                total = db.execute("SELECT COALESCE(SUM(cost), 0) FROM calls").fetchone()[0]
                if reserve is None:
                    return total
                if total + reserve > LIMIT:
                    raise JudgeUnavailableError(
                        f"Local $0.20 budget cannot cover the next reservation "
                        f"(${total / 1e9:.5f} used or reserved). Saved scores retained."
                    )
                return db.execute("INSERT INTO calls VALUES (?)", (reserve,)).lastrowid
        except sqlite3.Error as exc:
            raise JudgeUnavailableError("Budget ledger unavailable. Scoring paused.") from exc

    @property
    def estimated_usd(self):
        return self._write() / 1e9

    def reserve(self, args):
        limit = args["max_completion_tokens"]
        if args["model"] != STANDARD_MODEL or not 0 < limit <= CONTEXT:
            raise JudgeUnavailableError("Unsupported model or completion limit for this budget.")
        return self._write(reserve=CONTEXT * INPUT + limit * OUTPUT)

    def settle(self, ticket, usage):
        prompt = getattr(usage, "prompt_tokens", None)
        output = getattr(usage, "completion_tokens", None)
        if type(prompt) is not int or type(output) is not int or prompt <= 0 or output < 0:
            raise JudgeUnavailableError("Missing token usage. Kept the full reservation and paused.")
        self._write(settlement=(prompt * INPUT + output * OUTPUT, ticket))
