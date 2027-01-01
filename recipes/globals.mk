# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

# options
cmd := $(if $(JOB_COMMAND),$(JOB_COMMAND),aiaccel-job local)
job_ops := 

# general rules
STAGES = stage0 stage1 stage2 stage3 stage4 stage5

.PHONY: all clean status scores check-git download_hf_model $(STAGES) $(STAGES:%=skip-%) help
.NOTPARALLEL: stage3

# general rules
all: $(STAGES)

common_pre_dependencies = status .WAIT check-git

status:
	@echo ================================================================
	@$(foreach var,$(PRINT_VARIABLES), \
	$(if $(filter --,$(var)), \
			echo "----------------------------------------------------------------";, \
			echo -e "\033[33m$(var)\033[0m:" '$($(var))';) \
	)
	@echo ================================================================
	
# stage0: dataset preparation
stage0: | $(common_pre_dependencies) .WAIT $(stage0_dependencies)
	@echo -e "\033[1;34mStage0 finished\033[0m"

hdf5/: 
	@echo -e "\033[1;31m[ERROR] The directory 'hdf5/' does not exist.\033[0m"
	@echo "Please create it manually before running this script."
	@echo "Don't forget to configure stripe settings properly!"
	@echo ""
	@echo "Hint:"
	@echo "  mkdir -p hdf5/"
	@echo "  lfs setstripe -S 5M -c 8 hdf5/"
	@echo ""
	@exit 1

skip-stage0:
	touch $(stage0_dependencies)


# stage1: pre-processing
stage1: | $(common_pre_dependencies) .WAIT $(stage1_dependencies)
	@echo -e "\033[1;34mStage1 finished\033[0m"

skip-stage1:
	touch $(stage1_dependencies)


# stage2: hdf5 generation
stage2: | $(common_pre_dependencies) .WAIT $(stage2_dependencies)
	@echo -e "\033[1;34mStage2 finished\033[0m"

skip-stage2:
	touch $(stage2_dependencies)


# stage3: model preparation
stage3_dependencies ?= $(train_path)/.train.done
stage3_dependencies_hf ?= stage1
check_git_config = $(train_path)/config.yaml

ifneq ($(filter hf://%,$(train_path)),)
stage3_dependencies = $(stage3_dependencies_hf) download_hf_model
check_git_config = $$(hf download "$(patsubst hf://%,%,$(train_path))" merged_config.yaml --quiet)
endif

stage3: | $(common_pre_dependencies) .WAIT $(stage3_dependencies)
	@echo -e "\033[1;34mStage3 finished\033[0m"

%/.train.done: | stage2 %/config.yaml
	@set -e; \
	set -- \
		$*/train.* \
		$*/merged_config.yaml \
		$*/checkpoints \
		$*/events* \
		$*/hparams.yaml; \
	existing=""; \
	for file in "$$@"; do [ -e "$$file" ] && existing="$$existing $$file"; done; \
	if [ -n "$$existing" ]; then \
		echo "Found existing files/directories:"; printf '  %s\n' $$existing; \
		read -r -p "Delete these? [y/N]: " ans; \
		case "$$ans" in y|Y) rm -r $$existing ;; *) echo "Aborted."; exit 1 ;; esac; \
	fi
	$(cmd) train $(job_ops) \
		--n_gpus=$(shell aiaccel-config get-value $*/config.yaml n_gpus) \
		--walltime=$(shell aiaccel-config get-value $*/config.yaml walltime) \
		$(job_ops) $*/train.log -- \
			python -m aiaccel.torch.apps.train $*/config.yaml
	touch $@

skip-stage3:
	touch $(filter %.done,$(stage3_dependencies))

# stage4: inference
stage4: | $(common_pre_dependencies) .WAIT $(stage4_dependencies)
	@echo -e "\033[1;34mStage4 finished\033[0m"

skip-stage4:
	touch $(stage4_dependencies)


# stage5: evaluation
stage5: | $(common_pre_dependencies) .WAIT $(stage5_dependencies) .WAIT scores
	@echo -e "\033[1;34mStage5 finished\033[0m"

skip-stage5:
	touch $(stage5_dependencies)


# clean
clean:
	git clean -xdi

# utilities
check-git:
	@if [ "$$AIACCEL_SKIP_CHECK_GIT" = "1" ]; then \
		echo "AIACCEL_SKIP_CHECK_GIT=1 is set; skipping check-git."; \
	else \
		aiaccel-config check-git "$(check_git_config)" || { \
			printf '\033[31m%s\033[0m\n' \
				"ERROR: Uncommitted files detected. Please commit all files before running this command."; \
			exit 1; \
		}; \
	fi

download_hf_model:
	hf download "$(patsubst hf://%,%,$(train_path))"

help:
	@echo "Usage: make [TARGET]"
	@echo ""
	@echo "Available targets:"
	@echo "  all                    Run all stages sequentially"
	@echo "  status                 Print selected variables (from PRINT_VARIABLES)"
	@echo "  stageN                 Run each processing stage (N=0-5)"
	@echo "  skip-stageN            Skip stageN by touching dependencies (N=0-5)"
	@echo "  clean                  Interactively remove untracked and ignored files"
	@echo "  help                   Show this help message"
	@echo ""
	@echo "Example:"
	@echo "  make stage3 -j train_path=./models/dummy/"

.DEFAULT_GOAL := help


# global configuration
REQUIRED_MAKE_VERSION := 4.4
ifeq ($(shell expr $(MAKE_VERSION) \< $(REQUIRED_MAKE_VERSION)),1)
$(error GNU Make $(REQUIRED_MAKE_VERSION) or higher is required (found $(MAKE_VERSION)))
endif
