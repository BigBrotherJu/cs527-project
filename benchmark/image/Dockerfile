# check=skip=InvalidDefaultArgInFrom
# Task image: FlashInfer at REF_COMMIT^ on the CI image that commit was tested
# with. Built by benchmark/image/build.py, which passes CI_IMAGE, REF_COMMIT,
# the repository and task directories (REPO_DIR, TASK_MOUNT; defined in
# benchmark/core.py, Container) and the `task` context (copied to TASK_MOUNT).

ARG CI_IMAGE
FROM ${CI_IMAGE}

ARG REF_COMMIT
ARG REPO_DIR
ARG TASK_MOUNT
WORKDIR ${REPO_DIR}

# One RUN, so no layer holds upstream history:
# - fetch REF_COMMIT with depth 2 and check out its parent (refusing a merge
#   commit), with all submodules, then drop every .git;
# - first install the commit's own [build-system] requirements, which an
#   isolated build would fetch: older CI images are older than them (e.g.
#   setuptools 70 against a pyproject that needs >=77), and pip leaves
#   requirements that are already satisfied alone;
# - install like CI (scripts/setup_test_env.sh); BUILD_NVEP=0 skips the
#   multi-GPU NIXL-EP build;
# - re-init as a one-commit repo after the install, so generated files are never
#   in the agent's diff.
RUN git init -q . \
 && git remote add origin https://github.com/flashinfer-ai/flashinfer.git \
 && git fetch -q --depth 2 origin "${REF_COMMIT}" \
 && ! git rev-parse -q --verify 'FETCH_HEAD^2' \
 && git checkout -q 'FETCH_HEAD^' \
 && git submodule update -q --init --recursive --depth 1 \
 && find . -name .git -prune -exec rm -rf {} + \
 && rm -f .gitmodules \
 && python -c 'import sys; toml = __import__("tomllib" \
    if sys.version_info >= (3, 11) else "pip._vendor.tomli", \
    fromlist=["load"]); print("\n".join(toml.load(open( \
    "pyproject.toml", "rb"))["build-system"]["requires"]))' \
    | xargs -r -d '\n' pip install -q \
 && BUILD_NVEP=0 FLASHINFER_BUILD_NO_PIP=1 \
    pip install --no-build-isolation --no-deps -e . \
 && git config --global user.email agent@local \
 && git config --global user.name agent \
 && git config --global --add safe.directory '*' \
 && git init -q \
 && git add -A \
 && git commit -qm "initial"

COPY --from=task . ${TASK_MOUNT}/

CMD ["sleep", "infinity"]
