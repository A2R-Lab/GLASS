"""Exercise CI's policy selection against real Git history, without a GPU."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from receipt_policy import policy_for


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


class PolicyTests(unittest.TestCase):
    def test_toolchain_transition(self):
        with tempfile.TemporaryDirectory() as repo:
            before = os.getcwd()
            os.chdir(repo)
            try:
                git("init", "-q")
                git("config", "user.name", "Test")
                git("config", "user.email", "test@example.com")
                git("commit", "-qm", "base", "--allow-empty")
                base = git("rev-parse", "HEAD")
                policy = {"allowed_signers": ["maintainer"], "max_age_days": 180}
                receipt = {"repo": {"commit_sha": base}, "shards": [
                    {"name": n} for n in "vector dense factor tiers solvers robotics mathdx integration".split()]}

                def select(lane):
                    return policy_for(base, lane, receipt, policy)

                def commit(path):
                    p = Path(path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.touch()
                    git("add", path)
                    git("commit", "-qm", path)

                commit("docs/requirements.txt")
                commit("test/requirements.txt")
                commit(".github/workflows/ci.yml")
                self.assertEqual(select("desktop"), dict(policy, warn_on_age=True))
                commit("test/toolchains/sm87")
                self.assertTrue(select("desktop")["warn_on_age"])
                with self.assertRaisesRegex(ValueError, "newer than the base"):
                    select("sm87")
                receipt["repo"]["commit_sha"] = git("rev-parse", "HEAD")
                self.assertEqual(select("sm87"), dict(policy, warn_on_age=False,
                                                      max_age_days=30, allow_carried=False))
                commit("test/toolchains/all")
                for lane in ("desktop", "sm72", "sm87", "new-device"):
                    with self.assertRaisesRegex(ValueError, "predates"):
                        select(lane)
                receipt["repo"]["commit_sha"] = git("rev-parse", "HEAD")
                receipt["shards"].pop()
                with self.assertRaisesRegex(ValueError, "eight shards"):
                    select("desktop")
                with self.assertRaises(subprocess.CalledProcessError):
                    policy_for("unavailable-base", "desktop", receipt, policy)
            finally:
                os.chdir(before)


if __name__ == "__main__":
    unittest.main()
