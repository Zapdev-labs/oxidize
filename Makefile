# Thin wrapper: the build system lives in oxidize-c/Makefile.
# `make`, `make test`, `make cuda`, ... here behave as they do in oxidize-c/.

.DEFAULT_GOAL := build

%:
	$(MAKE) -C oxidize-c $@

Makefile: ;

.PHONY: build
build:
	$(MAKE) -C oxidize-c build
