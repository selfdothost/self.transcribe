# Build from the repo root: docker build -f docker/Dockerfile .
# (not published to PyPI — self-transcribe is a vendored, unpublished fork,
# so this installs from the local source tree rather than an index.)
FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04
WORKDIR /root
RUN apt-get update -y && apt-get install -y python3-pip
COPY . /root/self-transcribe
RUN pip3 install /root/self-transcribe
COPY docker/jfk.flac ./
CMD ["python3", "self-transcribe/docker/infer.py"]
