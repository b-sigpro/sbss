# Copyright (C) 2025-2026 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

# options
train_path := models/s5/sub.tf-locoformer

tag := tfloco
inference_name := $(tag)_$(shell date +"%Y-%m-%d-%H-%M-%S")_$(shell tr -dc 'a-z0-9' </dev/urandom | head -c 4)
inference_args := parallel_size=1 checkpoint_filename=last.ckpt
inference_command := python -m sbss.s5.pipelines.separate batch $$train_path $$src_path $$dst_path --threshold=0.5 --max_n_src=3
inference_path := results/$(inference_name)

# constants
PRINT_VARIABLES = \
	cmd job_ops -- \
	data -- \
	train_path -- \
	tag inference_args inference_command inference_name inference_path

INFERENCE_SPLITS = valid test eval
EVALUTE_CAPI_SPLITS = valid test

# stage0: dataset preparation
stage0_dependencies = data/

data/:
	@echo -e "\033[1;31m[ERROR] The directory 'data/' does not exist.\033[0m"
	@echo "Please prepare the DCASE 2026 Task 4 datasets separately and link the dataset directory here."
	@echo ""
	@echo "Hint:"
	@echo "  ln -s /path/to/dataset data"
	@echo ""
	@echo "See the Dataset section in README.md for details."
	@exit 1

# stage1: pre-processing
stage1_dependencies = \
	.1_dump_label_names.done \
	.1_dump_validation.done

# The label configuration must exist before check-git loads the model config.
check-git: | .1_dump_label_names.done

.1_dump_label_names.done: | data/
	python ./scripts/1_dump_label_names.py
	touch $@

.1_dump_validation.done: | stage0
	python ./scripts/1_dump_validation.py
	touch $@

# stage2: skip
stage2_dependencies = \
	stage1

# stage4: inference
stage4_dependencies = \
	$(INFERENCE_SPLITS:%=$(inference_path)/.4_inference.%.done)

# inference dev_set
$(inference_path)/.4_inference.%.done: | stage3
	if [ "$*" = "test" ]; then \
		src_path=data/dev_set/synthesized/$*/soundscape; \
	elif [ "$*" = "valid" ]; then \
		src_path=data.generated/$*/soundscape; \
	elif [ "$*" = "eval" ]; then \
		src_path=data/eval_set/synthesized/$*/soundscape; \
	else \
		echo "Unknown split: $*" >&2; \
		exit 1; \
	fi && \
	test -d "$$src_path" && \
	n_tasks=$$(find "$$src_path" -name "*.wav" | wc -l) && \
	train_path=$(train_path) && \
	dst_path=$(inference_path)/$*_out && \
	$(cmd) gpu $(job_ops) --walltime=0:30:0 --n_tasks=$$n_tasks --n_tasks_per_proc=128 $(inference_path)/jobs/_4_inference.$*.log -- \
		$(inference_command) $(inference_args) && \
	touch $@

# stage5: evaluation
stage5_dependencies = \
	$(EVALUTE_CAPI_SPLITS:%=$(inference_path)/.5_evaluate_capi_sdr.%.done) \
    $(inference_path)/.5_dump_eval_results_json.done

# evaluate dev_set
$(inference_path)/.5_evaluate_capi_sdr.%.done: | $(inference_path)/.4_inference.%.done
	$(cmd) cpu $(job_ops) --walltime=0:30:0 $(inference_path)/jobs/5_evaluate_capi_sdr.$*.log -- \
		python ./scripts/5_evaluate_capi_sdr.py $(inference_path) $*
	touch $@

$(inference_path)/.5_dump_eval_results_json.done: | $(inference_path)/.4_inference.eval.done
	$(cmd) cpu $(job_ops) --walltime=0:30:0 $(inference_path)/jobs/5_dump_eval_results_json.log -- \
		python ./scripts/5_dump_eval_results_json.py $(train_path) $(inference_path) $(inference_args)
	touch $@

scores:
	python ./scripts/summarize_scores.py $(inference_path)

# clean
clean:
	-rm -r \
		./hdf5/* \
		./jobs

	-rm .*.done

include ../globals.mk
