# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Package containing task implementations for various robotic environments."""

from importlib.util import find_spec

# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = ["utils"]
_HAS_ISAAC_TASKS = find_spec("isaaclab_tasks") is not None
if _HAS_ISAAC_TASKS:
	from isaaclab_tasks.utils import import_packages

	import_packages(__name__, _BLACKLIST_PKGS)
