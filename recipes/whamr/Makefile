# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

# options
mode = sup

data := mix_both_reverb
duration := 32000

# constants
PRINT_VARIABLES = \
	cmd job_ops -- \
	data duration -- \
	train_path -- \
	tag inference_command inference_name inference_path

SPLITS = tr cv tt
HDF5_SPLITS = tr cv
INFERENCE_SPLITS = cv tt

include $(mode).mk


# stage 0: dataset preparation
stage0_dependencies = hdf5/ .0_prepare_dataset.done

.0_prepare_dataset.done:
	python ./scripts/0_prepare_dataset.py
	touch $@


# stage1: pre-processing
stage1_dependencies =


# stage2: hdf5 generation
.2_make_hdf5_unsupervised.$(data)_$(duration).%.done: | stage0
	$(cmd) mpi --n_procs=4 $(job_ops) jobs/2_make_hdf5_unsupervised.$(data)_$(duration)/$*.log -- \
		python ./scripts/2_make_hdf5_unsupervised.py $* --data=$(data) --duration=$(duration) --parallel
	touch $@
	
.2_make_hdf5_supervised.$(data).%.done: | stage0
	$(cmd) mpi --n_procs=4 $(job_ops) jobs/2_make_hdf5_supervised.$(data)/$*.log -- \
		python ./scripts/2_make_hdf5_supervised.py $* --data=$(data) --parallel
	touch $@



# stage4: inference
stage4_dependencies = \
	$(INFERENCE_SPLITS:%=$(inference_path)/.4_inference.%.done)

$(inference_path)/.4_inference.%.done: | stage3
	n_tasks=$(shell find data/$*/$(data)/ -name "*.wav" | wc -l) && \
	train_path=$(train_path) && \
	src_path=data/$*/$(data)/ && \
	dst_path=$(inference_path)/$* && \
	$(cmd) gpu $(job_ops) --n_tasks=$$n_tasks $(inference_path)/jobs/4_inference.$*.log -- \
		$(inference_command)
	touch $@


# stage5: evaluation
stage5_dependencies = \
	$(INFERENCE_SPLITS:%=$(inference_path)/.5_evaluate_sdr.%.done) \
	$(INFERENCE_SPLITS:%=$(inference_path)/.5_evaluate_sisdr.%.done)

$(inference_path)/.5_evaluate_sdr.%.done: | $(inference_path)/.4_inference.%.done
	$(cmd) cpu $(job_ops) $(inference_path)/jobs/5_evaluate_sdr.$*.log -- \
		python ./scripts/5_evaluate_sdr.py $* $(inference_path) --data=$(data)
	touch $@

$(inference_path)/.5_evaluate_sisdr.%.done: | $(inference_path)/.4_inference.%.done
	$(cmd) cpu $(job_ops) $(inference_path)/jobs/5_evaluate_sisdr.$*.log -- \
		python ./scripts/5_evaluate_sisdr.py $* $(inference_path) --data=$(data)
	touch $@

scores:
	python ./scripts/summarize_scores.py $(inference_name)

# clean
clean:
	-rm -r \
		./data \
		./hdf5/* \
		./jobs

	-rm .*.done

include ../globals.mk