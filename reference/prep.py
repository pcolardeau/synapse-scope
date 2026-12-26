from gguf import GGUFReader
import json,sys
r=GGUFReader('model.gguf');t={x.name:x for x in r.tensors}
o=open('weights.bin','wb');w=lambda n:o.write(t[n].data.tobytes())
w('output_norm.weight')
for l in range(30):w(f'blk.{l}.attn_norm.weight');w(f'blk.{l}.ffn_norm.weight')
for l in range(30):
  for n in 'attn_q attn_k attn_v attn_output ffn_gate ffn_up ffn_down'.split():w(f'blk.{l}.{n}.weight')
w('token_embd.weight');print(o.tell())
S=lambda k:[bytes(r.fields[k].parts[i]).decode() for i in r.fields[k].data]
json.dump({'tokens':S('tokenizer.ggml.tokens'),'merges':S('tokenizer.ggml.merges')},open('tok.json','w'),ensure_ascii=False,separators=(',',':'))
print(S('tokenizer.chat_template'))
