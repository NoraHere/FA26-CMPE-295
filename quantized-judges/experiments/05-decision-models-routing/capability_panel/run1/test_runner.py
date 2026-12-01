import json
from pathlib import Path
import tempfile
import unittest
import runner


class RunnerPureTests(unittest.TestCase):
    def test_generation_contract(self):
        kw=runner.generation_kwargs(dict(eos_token_id=[7,8],pad_token_id=None,bos_token_id=2))
        self.assertEqual(kw['max_new_tokens'],256); self.assertFalse(kw['do_sample'])
        self.assertEqual(kw['num_beams'],1); self.assertEqual(kw['pad_token_id'],7)
        self.assertEqual(kw['repetition_penalty'],1.0); self.assertTrue(kw['use_cache'])
        with self.assertRaises(ValueError): runner.generation_kwargs(dict(eos_token_id=[]))

    def test_native_user_template(self):
        class Fake:
            chat_template='invented'
            def apply_chat_template(self,messages,**kw):
                self.messages=messages; self.kw=kw; return [4,5,6]
            def decode(self,ids,**kw): return '<user>invented</user><assistant>'
        tok=Fake(); out=runner.token_record(tok,'invented')
        self.assertEqual(tok.messages,[dict(role='user',content='invented')])
        self.assertEqual(tok.kw,dict(tokenize=True,add_generation_prompt=True,return_dict=False))
        self.assertEqual(out['input_token_ids'],[4,5,6]); self.assertEqual(out['input_tokens'],3)

    def test_input_rejects_key_leakage_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'inputs.jsonl'; row=dict(id='a',group_id='g',role='direct',split='TEST',state='invented')
            p.write_text(json.dumps(row)); self.assertEqual(runner.read_inputs(p),[row])
            p.write_text(json.dumps(row)+'\n'+json.dumps(row))
            with self.assertRaises(ValueError): runner.read_inputs(p)
            row['gold']=3; p.write_text(json.dumps(row))
            with self.assertRaises(ValueError): runner.read_inputs(p)


if __name__=='__main__': unittest.main()
