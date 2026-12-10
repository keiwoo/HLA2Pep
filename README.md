This repository contains relevant information of our research article *Rapid design of nonapeptides for multi-HLA presentation*

## Reproduce quickly

### 1. Setup running environment
> [!IMPORTANT]
> Native **ESMC** support was added to Hugging Face `transformers` starting in **v5.16.0**, which was not yet available when we trained our model. Use the environment setup below to aviod incompatibility.

1. Create and activate a virtual environment with `python=3.12.x`
2. Install esm package with `pip install esm==3.4.0`, this will handle all necessary package
3. Download `transformers-4.57.6-py3-none-any.whl` to your path from [release](https://github.com/keiwoo/HLA2Pep/releases) and install with `pip install --force-reinstall --no-deps --no-index transformers-4.57.6-py3-none-any.whl`

### 2. Run the generation
The pre-trained models are at [Hugging Face](https://huggingface.co/keiwoo/HLA2Pep) and will automatically download. If your machine is offline, please download them manually in singal folder and replace `model_name` with download path.
```
from transformers import EncoderDecoderModel, AutoTokenizer  
import torch

torch.cuda.manual_seed_all(42) # If you want different sequences every generation, uncomment this line. 
device = torch.device('cuda:0')

model_name = 'keiwoo/HLA2Pep' # or 'your_download_path/'
model = EncoderDecoderModel.from_pretrained(
    model_name, 
    dtype=torch.float16,    # If your device does not support `BF16` precision mode
                            # (GPU based on NVIDIA's Ampere and its subsequent architectures), you should comment this line.
    ).to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_name)

sample_kwargs = {
    'do_sample': True,
    'top_k': 50,
    'top_p': 0.9,
    'temperature': 0.95,
    'num_return_sequences': 1024,
    'max_new_tokens': 16
}
inputs = "YYAMYREISTNTYESNLYLRYDSYTWAEWAYLWY|YYATYGENMASTYENIAYIRYDSYTWAVLAYLWY" # Single HLA pseudo sequence or six at most split by "|".
tokenized = tokenizer(inputs, return_tensors="pt", max_length= 256, truncation=True).to(device)
outputs = model.generate(**tokenized, **sample_kwargs) 


pep = tokenizer.batch_decode(outputs, skip_special_tokens=True)
pep = [i.replace(' ', '') for i in pep]
print(pep)
# ['VSLGLTAAW', 'TVAGIFHEY', 'KVFEAAVKF', ...]
```

### 3. Reproduce the model
> [!NOTE]
> Install extra package first `pip install datasets==5.0.0` 

1. Download dataset from [Hugging Face](https://huggingface.co/datasets/keiwoo/HLA2Pep). If your machine is offline, please download [ESMC-300M](https://huggingface.co/keiwoo/ESMC-300M) and [RoBERTpep](https://huggingface.co/keiwoo/RoBERTpep) manually in seperate folder and replace `model_name` with download path.
2. Change the dataset and save path (or model path)at [line 20](./train.py#L20) and [line 21](./train.py#L21). 
3. Simply run `CUDA_VISIBLE_DEVICES=1 python train.py` (edit CUDA_VISIBLE_DEVICES according to your machine and make sure it only has a **single** number to train on single GPU).

If you want to use different dataset, make sure it is saved in the same JSON line format as we provide. After that, you can replace `model_name` with your model path to test and generate using code above.

> If your device does not support `BF16` precision mode (GPU based on NVIDIA's Ampere and its subsequent architectures), you should set `bf16=False` at [line 32](./train.py#L32) and [line 129](./train.py#L129) which will cost 4x time more than at most.

## Acknowledgment
We express our thanks to these researches.

> Jurtz V, Paul S, Andreatta M et al. NetMHCpan-4.0: Improved Peptide-MHC Class I Interaction Predictions Integrating Eluted Ligand and Peptide Binding Affinity Data. J Immunol 2017;199:3360–3368.
> 
> Reynisson B, Alvarez B, Paul S et al. NetMHCpan-4.1 and NetMHCIIpan-4.0: improved predictions of MHC antigen presentation by concurrent motif deconvolution and integration of MS MHC eluted ligand data. Nucleic Acids Res 2020;48:W449–W454.
> 
> O'Donnell TJ, Rubinsteyn A, and Laserson U. MHCflurry 2.0: Improved Pan-Allele Prediction of MHC Class I-Presented Peptides by Incorporating Antigen Processing. Cell Syst 2020;11:418–419.
> 
> Chu YY, Zhang Y, Wang QK et al. A transformer-based model to predict peptide-HLA class I binding and optimize mutated peptides for vaccine design. Nat Mach Intell 2022;4:300–311.
> 
> Xu H, Hu R, Dong X et al. ImmuneApp for HLA-I epitope prediction and immunopeptidome analysis. Nat Commun 2024;15:8926.
> 
> Que J, Xue G, Wang T et al. Identifying T cell antigen at the atomic level with graph convolutional network. Nat Commun 2025;16:5171.
> 
> Wohlwend J, Nathan A, Shalon N et al. Deep learning enhances the prediction of HLA class I-presented CD8(+) T cell epitopes in foreign pathogens. Nat Mach Intell 2025;7:232–243.

