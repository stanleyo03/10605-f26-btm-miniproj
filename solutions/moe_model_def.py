"""
model_def.py for a mixture-of-MLPs student (code/students.py MoEGPT): train.py copies this file into the
output directory as model_def.py, with students.py next to it, and the weights in model.pt.
"""

import students  # the copy of code/students.py in this directory (create_submission puts it on the path)


def load_model(directory, device):
    return students.load_moe(directory, device)
