# Forecast Lambda image. Build from the repo root:
#   docker build --platform linux/amd64 --provenance=false -f deploy/Dockerfile -t demand-forecast .
FROM public.ecr.aws/lambda/python:3.13

# LightGBM needs the OpenMP runtime.
RUN dnf install -y libgomp && dnf clean all

COPY deploy/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY forecast.py mem_utils.py baseline.py combine_forecast.py lambda_handler.py ${LAMBDA_TASK_ROOT}/
COPY data/external/holiday.tsv ${LAMBDA_TASK_ROOT}/data/external/holiday.tsv

CMD ["lambda_handler.handler"]
