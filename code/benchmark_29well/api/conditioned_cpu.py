import sys
sys.path.insert(0,'.')
from conditioned import *
assert nn.device=='cpu' and Path('labels/done').exists()
nn.fold=add_llm;nn.torch.set_num_threads(1)
for k in reversed(range(29)):
 if Path('hardware.log').exists():break
 nn.batch(k,models=['LLM'])
