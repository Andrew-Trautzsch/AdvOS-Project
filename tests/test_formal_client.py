"""Formal-client tests use synthetic local SSE streams, never the model API."""
import asyncio
import json
from pathlib import Path
import sys
import unittest
from aiohttp import web, ClientSession

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import formal_client as client


class TimingTests(unittest.TestCase):
    def test_exact_token_times_and_denominators(self):
        groups=[{'token_ids':[i],'t_mono_ns':1_000_000_000+offset}
                for i,offset in enumerate((1_000_000,3_000_000,6_000_000))]
        result=client.trace_metrics(groups,1_000_000_000,1_007_000_000,3)
        self.assertEqual(result['ttft_ms'],1)
        self.assertEqual(result['tpot_ms'],2.5)
        self.assertEqual(result['latency_ms'],7)
        self.assertEqual(result['itl_ms'],[2,3])
        self.assertTrue(result['itl_measurement_valid'])

    def test_multi_token_events_do_not_invent_arrival_times(self):
        groups=[{'token_ids':[1,2],'t_mono_ns':100},{'token_ids':[3],'t_mono_ns':300}]
        result=client.trace_metrics(groups,0,400,3)
        self.assertFalse(result['itl_measurement_valid'])
        self.assertEqual(result['itl_ms'],[])

    def test_usage_mismatch_is_not_valid_itl(self):
        result=client.trace_metrics([{'token_ids':[1],'t_mono_ns':100}],0,200,2)
        self.assertFalse(result['token_count_matches_usage'])
        self.assertFalse(result['itl_measurement_valid'])

    def test_final_eos_is_excluded_without_fabricating_an_arrival(self):
        groups=[{'token_ids':[19202],'t_mono_ns':1000000},
                {'token_ids':[13,151645],'t_mono_ns':3000000}]
        result=client.trace_metrics(groups,0,4000000,3,(151645,))
        self.assertTrue(result['itl_measurement_valid'])
        self.assertEqual(result['itl_ms'],[2])
        self.assertEqual(result['observed_output_tokens'],3)
        self.assertEqual(result['terminal_tokens_excluded_from_itl'],1)
        self.assertEqual(groups[-1]['token_ids'],[13,151645])

    def test_nonterminal_batch_remains_invalid_even_with_final_eos(self):
        groups=[{'token_ids':[1,2,151645],'t_mono_ns':100}]
        result=client.trace_metrics(groups,0,200,3,(151645,))
        self.assertFalse(result['itl_measurement_valid'])
        self.assertEqual(result['itl_ms'],[])

    def test_slo_rejects_error_truncation_and_each_threshold(self):
        config={'slo':{'ttft_ms':1000,'tpot_ms':100,'end_to_end_ms':60000}}
        row={'error':'','finish_reason':'stop','ttft_ms':100,'tpot_ms':15,'latency_ms':5000}
        self.assertTrue(client.meets_slo(row,config))
        for field,value in [('error','failure'),('finish_reason','length'),('ttft_ms',1001),('tpot_ms',101),('latency_ms',60001)]:
            self.assertFalse(client.meets_slo({**row,field:value},config))


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_sessions_are_sequential_and_global_concurrency_is_bounded(self):
        items=[{'session_id':sid,'turn':turn} for sid in ('a','b','c') for turn in (1,2,3)]
        active=set();maximum=0;seen={sid:[] for sid in ('a','b','c')}
        async def execute(index,item):
            nonlocal maximum
            sid=item['session_id'];self.assertNotIn(sid,active)
            active.add(sid);maximum=max(maximum,len(active));seen[sid].append(item['turn'])
            await asyncio.sleep(.002);active.remove(sid)
            return index
        result=await client.ordered_sessions(items,2,execute)
        self.assertEqual(result,list(range(9)))
        self.assertEqual(maximum,2)
        self.assertTrue(all(turns==[1,2,3] for turns in seen.values()))

    async def test_stream_ignores_role_events_but_counts_empty_text_tokens(self):
        async def handler(request):
            response=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
            await response.prepare(request)
            events=[{'choices':[{'delta':{'role':'assistant'},'token_ids':[]}]}]
            events += [{'choices':[{'delta':{'content':text},'token_ids':[token]}]}
                       for text,token in [('A',10),('',11),('B',12)]]
            events += [{'choices':[{'delta':{},'finish_reason':'stop'}],
                        'usage':{'prompt_tokens':100,'completion_tokens':3,'prompt_tokens_details':{'cached_tokens':32}}}]
            for event in events:
                await response.write(('data: '+json.dumps(event)+'\n\n').encode());await asyncio.sleep(.002)
            await response.write(b'data: [DONE]\n\n');await response.write_eof();return response
        app=web.Application();app.router.add_post('/',handler)
        runner=web.AppRunner(app);await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
        port=site._server.sockets[0].getsockname()[1]
        try:
            async with ClientSession() as session:row,groups=await client.receive(session,'http://127.0.0.1:'+str(port)+'/',{})
            self.assertEqual(row['error'],'');self.assertEqual(row['model_answer'],'AB')
            self.assertEqual(row['cached_prompt_tokens'],32);self.assertEqual(len(groups),3)
            self.assertTrue(row['itl_measurement_valid']);self.assertTrue(all(g['t_wall_iso'] for g in groups))
        finally:await runner.cleanup()


if __name__=='__main__':unittest.main()
