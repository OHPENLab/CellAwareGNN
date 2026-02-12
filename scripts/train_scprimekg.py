import argparse
import os
import sys
import torch
import numpy as np
import random
import pandas as pd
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
    parser = argparse.ArgumentParser(description="Train CellAwareGNN on scPrimeKG (PKG-U-K)")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the scPrimeKG data folder")
    parser.add_argument("--test_set_path_format", type=str, required=True, help="Path format to the test set exported from PKG (e.g., /path/to/kg1/disease_stratified_{seed}/test_edges_nodeid.csv)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the model and results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Random seeds to run")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs for finetuning")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on (e.g., cuda:0 or cpu)")
    parser.add_argument("--model_name", type=str, default="TxGNN", help="Model name")
    
    args = parser.parse_args()
    
    for seed in args.seeds:
        set_seed(seed)
        print(f"Running: seed={seed}, model={args.model_name}")
        
        name = '_'.join([args.model_name, str(seed), 'disease_stratified'])
        pretrain_path = os.path.join(args.output_path, name, 'pretrain')
        finetune_path = os.path.join(args.output_path, name, 'finetune')
        
        Path(pretrain_path).mkdir(parents=True, exist_ok=True)
        Path(finetune_path).mkdir(parents=True, exist_ok=True)
        
        # Resolve test set path
        if "{seed}" in args.test_set_path_format:
            test_set_path = args.test_set_path_format.format(seed=seed)
        else:
            test_set_path = args.test_set_path_format
            
        print(f"Loading test set from: {test_set_path}")
        
        # Initialize Data
        data = TxData(data_folder_path=args.data_path)
        data.prepare_split(
            split='pregenerated_test',
            seed=seed,
            no_kg=False,
            disease_eval_idx=test_set_path 
        )
        
        # Sanity Check
        print(f"Performing sanity check on test set size...")
        if os.path.exists(test_set_path):
            df_test_input = pd.read_csv(test_set_path)
            input_size = len(df_test_input)
            loaded_size = len(data.df_test)
            print(f"Input test set size (rows): {input_size}")
            print(f"Loaded test set size (edges): {loaded_size}")
            
            if loaded_size > 3 * input_size:
                print("WARNING: Loaded test set size is suspiciously large compared to input. Potential duplication bug.")
            else:
                print("Sanity check passed.")
        else:
            print(f"WARNING: Could not find {test_set_path} for sanity check.")

        # Initialize Model
        model = TxGNN(
            data=data,
            weight_bias_track=False,
            proj_name='CellAwareGNN',
            exp_name=name,
            device=args.device
        )
        
        model.model_initialize(
            n_hid=100, 
            n_inp=100, 
            n_out=100, 
            proto=(args.model_name != 'GNN'),
            proto_num=3,
            attention=(args.model_name == 'TxAT'),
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
