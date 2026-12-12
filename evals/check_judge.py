"""Small live judge check; never reports application benchmark scores.
Run: python -m evals.check_judge
"""
import asyncio
import json
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault('RAGAS_DO_NOT_TRACK','true')
from evals.metrics import _build_judge
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall, AnswerCorrectness

async def main():
    llm, emb = _build_judge()
    row = dict(user_input='What is Redis?', response='Redis is a database.',
               reference='Redis is a database.', retrieved_contexts=['Redis is a database.'])
    results = {}
    for name, cls, fields, needs_emb in [
        ('faithfulness', Faithfulness, ['user_input','response','retrieved_contexts'], False),
        ('answer_relevancy', AnswerRelevancy, ['user_input','response'], True),
        ('context_precision', ContextPrecision, ['user_input','reference','retrieved_contexts'], False),
        ('context_recall', ContextRecall, ['user_input','reference','retrieved_contexts'], False),
        ('answer_correctness', AnswerCorrectness, ['user_input','response','reference'], True),
    ]:
        try:
            metric=cls(llm=llm, **({'embeddings':emb} if needs_emb else {}))
            result=await metric.ascore(**{k:row[k] for k in fields})
            results[name]={'status':'ok','value':float(result.value)}
        except Exception as exc:
            results[name]={'status':'error','type':type(exc).__name__, 'http_status':getattr(exc,'status_code',None)}
        print(name,results[name],flush=True)
        if results[name].get('http_status') in (401,403,404,429):
            break
    folder=Path(__file__).parent/'results';folder.mkdir(exist_ok=True)
    (folder/'judge-smoke.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    await llm.client.close()
    if any(v['status']!='ok' for v in results.values()):
        raise SystemExit(1)

if __name__ == '__main__':
    asyncio.run(main())
