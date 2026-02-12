import argparse
import os
import sys
import torch
import numpy as np
import random
from pathlib import Path

# Add parent directory to path to allow importing txgnn
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from txgnn import TxData, TxGNN, TxEval

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Train CellAwareGNN on Original KG (PKG)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the KG data folder")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the model and results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Random seeds to run")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs for finetuning")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on (e.g., cuda:0 or cpu)")
    parser.add_argument("--model_name", type=str, default="TxGNN", help="Model name")
    parser.add_argument("--test_size", type=float, default=0.3, help="Test size for disease stratified split")
    
    args = parser.parse_args()

    split = 'disease_stratified'
    
    for seed in args.seeds:
        set_seed(seed)
        print(f"Running: split={split}, seed={seed}, model={args.model_name}")
        
        name = '_'.join([args.model_name, str(seed), split])
        pretrain_path = os.path.join(args.output_path, name, 'pretrain')
        finetune_path = os.path.join(args.output_path, name, 'finetune')
        
        Path(pretrain_path).mkdir(parents=True, exist_ok=True)
        Path(finetune_path).mkdir(parents=True, exist_ok=True)
        
        # Initialize Data
        data = TxData(data_folder_path=args.data_path)
        data.prepare_split(split=split, seed=seed, no_kg=False, test_size=args.test_size)
        
        # Initialize Model
        model = TxGNN(
            data=data,
            weight_bias_track=False,
            proj_name='CellAwareGNN',
            exp_name=name,
            device=args.device
        )
        
        # Model Configuration
        proto = True if args.model_name != 'GNN' else False
        attention = True if args.model_name == 'TxAT' else False
        
        model.model_initialize(
            n_hid=100, 
            n_inp=100, 
            n_out=100, 
            proto=proto,
            proto_num=3,
            attention=attention,
            sim_measure='all_nodes_profile',
            agg_measure='rarity'
        )
        
        # Pretraining
        if args.model_name == 'TxGNN':
            print("Starting pretraining...")
            model.pretrain(
                n_epoch=2, 
                learning_rate=1e-3, 
                batch_size=1024, 
                train_print_per_n=20,
                save_path=pretrain_path
            )
        
        model.save_model(pretrain_path)
        
        # Finetuning
        print("Starting finetuning...")
        model.finetune(
            n_epoch=args.epochs, 
            learning_rate=5e-4, 
            train_print_per_n=5, 
            valid_per_n=20
        )
        
        model.save_model(finetune_path)
        
        # Evaluation
        print('#' * 50)
        print('Evaluating on test set...')
        
        # Load best model for evaluation
        model.load_pretrained(finetune_path)
        
        evaluator = TxEval(model=model)
        evaluator.eval_disease_centric(
            disease_idxs='test_set', 
            show_plot=False, 
            verbose=True, 
            save_result=True, 
            return_raw=False,
            save_name=os.path.join(args.output_path, name, 'test_set'),
            eval_disease_idx_on_all_types=True
        )
        print("Finished evaluation.")

if __name__ == "__main__":
    main()
