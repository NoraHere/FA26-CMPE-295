import unittest
from runner import generation_kwargs,chat_kwargs,parse_max_memory,token_record,MAX_NEW_TOKENS,MAX_CONTEXT,HEALTH_PROMPTS


class RunnerFixtures(unittest.TestCase):
    def test_matched_budget_and_modes(self):
        cfg=generation_kwargs(dict(eos_token_id=[1,2],pad_token_id=0,bos_token_id=0))
        self.assertEqual(cfg['max_new_tokens'],2048); self.assertEqual(MAX_CONTEXT,8192)
        self.assertFalse(cfg['do_sample']); self.assertTrue(cfg['disable_compile'])
        self.assertEqual(cfg['repetition_penalty'],1.0); self.assertEqual(cfg['num_beams'],1)
        self.assertEqual(chat_kwargs('qwen3-no-thinking')['enable_thinking'],False)
        self.assertNotIn('enable_thinking',chat_kwargs('native'))
        self.assertEqual(len(HEALTH_PROMPTS),3)
    def test_explicit_gpu_cpu_limits_only(self):
        self.assertEqual(parse_max_memory('{"0":"8GiB","cpu":"10GiB"}'),{0:'8GiB','cpu':'10GiB'})
        for text in ['{}','{"0":"8GiB"}','{"0":"8GiB","cpu":"10GiB","disk":"20GiB"}','{"0":"-8GiB","cpu":"10GiB"}']:
            with self.assertRaises(ValueError): parse_max_memory(text)
    def test_native_tokenization_no_thinking(self):
        class Fake:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;self.kwargs=kwargs;return [7,8]
            def decode(self,ids,**kwargs): return 'invented assistant prefix'
        t=Fake(); result=token_record(t,'invented','qwen3-no-thinking')
        self.assertEqual(t.messages,[{'role':'user','content':'invented'}]); self.assertFalse(t.kwargs['enable_thinking'])
        self.assertTrue(t.kwargs['add_generation_prompt']); self.assertEqual(result['input_token_ids'],[7,8])


if __name__=='__main__': unittest.main()
