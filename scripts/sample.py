import argparse
import random
from typing import Optional
import torch
import numpy as np
from pymatgen.io.cif import CifWriter
from sample_api import construct_dataset_from_json, construct_dataset_from_syminfo, generate_structures_from_dataset
import os

def _set_seed(seed: Optional[int], *, deterministic: bool = False, deterministic_warn_only: bool = False) -> None:
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if deterministic and hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=bool(deterministic_warn_only))

def main(args):

    _set_seed(
        args.seed,
        deterministic=bool(args.deterministic),
        deterministic_warn_only=bool(args.deterministic_warn_only),
    )

    tar_dir = args.save_path
    os.makedirs(tar_dir, exist_ok=True)

    if args.json_file != '':
        dataset = construct_dataset_from_json(args.json_file)

    else:
        assert args.spacegroup > 0 and args.wyckoff_letters != ''
        if ',' in args.wyckoff_letters:
            wyckoff_letters = args.wyckoff_letters.split(',')
        else:
            wyckoff_letters = args.wyckoff_letters

        if args.atom_types != '':
            atom_types = args.atom_types.split(',')
        else:
            atom_types = None

        dataset = construct_dataset_from_syminfo(args.spacegroup, wyckoff_letters, atom_types)

    structure_list = generate_structures_from_dataset(args.model_path, dataset, args.batch_size, args.step_lr)


    print("Saving structures.")
    for i,structure in enumerate(structure_list):
        tar_file = os.path.join(tar_dir, f"{i+1}.cif")
        if structure is not None:
            writer = CifWriter(structure)
            writer.write_file(tar_file)
        else:
            print(f"{i+1} Error Structure.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--step_lr', default=1e-5, type=float)
    parser.add_argument('--spacegroup', default=0, type=int)
    parser.add_argument('--wyckoff_letters', default='', type=str)
    parser.add_argument('--atom_types', default='', type=str)
    parser.add_argument('--json_file', default='', type=str)
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--deterministic-warn-only', action='store_true')

    args = parser.parse_args()

    main(args)
