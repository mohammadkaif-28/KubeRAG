"""Conservative command references for display, independent of scoring."""
import re


def command_sources(answer, passages):
    lines = [{line.strip() for line in str(p).removeprefix("CONTENT: ").splitlines()}
             for p in passages]
    matches = {}
    for line in answer.splitlines():
        for text in [line.strip(), *re.findall(r"`([^`]+)`", line)]:
            if not text.startswith(("kubectl ", "minikube ", "databricks ")):
                continue
            refs = [i for i, source in enumerate(lines, 1) if text in source]
            if refs:
                matches[text] = refs
    return matches
