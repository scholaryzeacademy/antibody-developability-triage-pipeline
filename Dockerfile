# Optional reproducibility image for the main pipeline (Stages 1-2, 3a/3c, 4-6).
# Aggrescan3D (Stage 3b) runs in its own isolated environment
# (envs/environment-aggrescan3d.yml) and is not included here.
FROM condaforge/miniforge3:latest

WORKDIR /app

COPY environment.yml .
RUN conda env create -f environment.yml && conda clean -afy

COPY . .

SHELL ["conda", "run", "-n", "antibody-developability-triage", "/bin/bash", "-c"]
ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "antibody-developability-triage"]
CMD ["pytest", "tests/", "-q"]
