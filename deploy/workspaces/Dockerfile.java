# 开发环境 · Java：OpenJDK + Maven + JupyterLab（JJava 内核，可在 Notebook 里直接写 Java）；uid 10001
FROM python:3.11-slim
RUN sed -i 's#deb.debian.org#mirrors.tuna.tsinghua.edu.cn#g' /etc/apt/sources.list.d/*.sources && apt-get update \
 && mkdir -p /usr/share/man/man1 && apt-get install -y --no-install-recommends default-jdk-headless maven git curl ca-certificates procps \
 && rm -rf /var/lib/apt/lists/*
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
COPY jjava-1.0a8-py3-none-any.whl /tmp/
RUN pip install --no-cache-dir "jupyterlab>=4.4,<5" /tmp/jjava-1.0a8-py3-none-any.whl
COPY settings.xml /etc/maven/settings.xml
RUN useradd -u 10001 -m -d /home/dev -s /bin/bash dev && java -version && mvn -v && jupyter kernelspec list
ENV LANG=C.UTF-8 PIP_USER=1
USER 10001
