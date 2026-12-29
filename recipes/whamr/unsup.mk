# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

# options

train_path := models/nfastfca/unet

tag := nfca
inference_name := $(tag)_$(shell date +"%Y-%m-%d-%H-%M-%S")_$(shell tr -dc 'a-z0-9' </dev/urandom | head -c 4)
inference_command := python -m sbss.nfca.pipelines.separate batch $$train_path $$src_path $$dst_path
inference_path := results/$(inference_name)

# stage 2
stage2_dependencies = \
	$(HDF5_SPLITS:%=.2_make_hdf5_unsupervised.$(data)_$(duration).%.done)
