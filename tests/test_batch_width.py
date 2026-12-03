"""How wide a padded training batch is (LMTrainDataset.batch_width) and the --pad-multiple argument that sets
the rounding. Needs torch, skipped without it; the rest of the training stack is replaced where missing."""
import argparse
import importlib
import os
import sys
import types

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")       # before the stand-ins below: it looks for accelerate when first imported

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAND_INS = {
    "deepspeed": {"add_config_arguments": lambda parser: parser},
    "accelerate": {"load_checkpoint_and_dispatch": None, "init_empty_weights": None},
    "peft": {"get_peft_model": None, "LoraConfig": None, "TaskType": None, "PeftModel": None},
}


@pytest.fixture(scope="module")
def repo_modules():
    for name, attributes in STAND_INS.items():
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__dict__.update(attributes)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    return importlib.import_module("data_utils.lm_datasets").LMTrainDataset, importlib.import_module("arguments")


def width(dataset_class, lengths, max_length=768, dynamic=True, **args):
    """the width of a batch whose rows have these numbers of tokens"""
    stub = types.SimpleNamespace(max_length=max_length, args=types.SimpleNamespace(dynamic_pad_effective=dynamic, **args))
    return dataset_class.batch_width(stub, [{"input_ids": np.arange(n)} for n in lengths])


def test_without_the_argument_the_width_is_rounded_up_to_64_as_before(repo_modules):
    dataset_class, _ = repo_modules
    assert width(dataset_class, [100, 130]) == 192            # the longest row needs 129 columns
    assert width(dataset_class, [100, 130], pad_multiple=64) == 192


def test_a_smaller_multiple_gives_a_narrower_batch(repo_modules):
    dataset_class, _ = repo_modules
    assert width(dataset_class, [100, 130], pad_multiple=8) == 136
    assert width(dataset_class, [100, 130], pad_multiple=1) == 129
    assert width(dataset_class, [100, 129], pad_multiple=8) == 128      # already a multiple: no extra column


def test_never_wider_than_max_length(repo_modules):
    dataset_class, _ = repo_modules
    assert width(dataset_class, [100, 5000], pad_multiple=8) == 768
    assert width(dataset_class, [100, 5000]) == 768
    assert width(dataset_class, [90], max_length=100, pad_multiple=64) == 100


def test_without_dynamic_padding_the_multiple_changes_nothing(repo_modules):
    dataset_class, _ = repo_modules
    assert width(dataset_class, [100, 130], dynamic=False, pad_multiple=8) == 768


def test_the_argument_is_known_to_the_parser(repo_modules):
    # get_args() ignores arguments it does not know, so a misspelt or missing one would silently do nothing
    _, arguments = repo_modules
    parser = argparse.ArgumentParser()
    arguments.add_data_args(parser)
    assert parser.parse_args([]).pad_multiple == 64
    assert parser.parse_args(["--pad-multiple", "8"]).pad_multiple == 8
