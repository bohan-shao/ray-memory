import torch, sentencepiece as spm
from echo.wan_video_text_encoder import WanTextEncoder
from load_weights import fetch
import json
from pathlib import Path

prompts=[
    'A smooth horizontal camera pan across a detailed real-world environment. Realistic scene, natural lighting, steady camera motion.',
    'oversaturated colors, overexposed, static, blurry details',
    'The camera pans smoothly inside a realistic room. Detailed interior, stable geometry, natural lighting.',
    'The camera pans smoothly across a realistic outdoor environment. Detailed scenery, stable geometry, natural lighting.'
]

@torch.inference_mode()
def main():
    f=fetch("models_t5_umt5-xxl-enc-bf16.pth")
    with torch.device("meta"):
        net=WanTextEncoder()
    sd=torch.load(f,weights_only=True,map_location='cpu')
    f.close()
    print(list(sd)[:4])
    net.load_state_dict(sd,strict=True,assign=True)
    del sd
    net=net.eval().to('cuda',torch.bfloat16)
    sp=spm.SentencePieceProcessor(model_file='weights/google/umt5-xxl/spiece.model')
    ids=torch.zeros((len(prompts),512),device='cuda',dtype=torch.long)
    for i,p in enumerate(prompts):
        tok=sp.encode(p)+[sp.eos_id()]
        ids[i,:len(tok)]=torch.tensor(tok,device='cuda')
    mask=ids.ne(0).long()
    ctx=net(ids,mask)*mask[:,:,None]
    assert torch.isfinite(ctx).all()
    torch.save(ctx.cpu(),'text.pt')
    Path('prompts.json').write_text(json.dumps(prompts,indent=2))
    print('text OK',ctx.shape,ctx.std())
if __name__=='__main__':
    main()
