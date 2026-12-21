# Run the forecast on AWS Lambda

```
Client data -> S3 input/ -> Step Functions -> Lambda "client" + Lambda "demand" (in parallel)
                                           -> Lambda "combine" -> S3 forecasts/latest/ -> website
```

One container image serves all three steps. The website only reads finished files; it never runs a model.

**Does it fit?** Lambda allows 15 minutes and up to 10,240 MB per run. On a laptop limited to 6
threads, a 28-day forecast took 2.6 minutes (client) and 3.1 minutes (demand); the client model peaked
at 1.8 GB. Lambda CPUs are slower, so measure the first real run. If it nears 15 minutes as history
grows, run the same image on ECS Fargate, which has no such limit.

**Status:** the Python code is unit tested against a fake S3. The image has not been built and
nothing has been deployed to AWS yet.

## Input files

Tab-separated, dates as YYYY-MM-DD, in `s3://<bucket>/input/`. Replace them before each run.

| File | Columns used | Notes |
|---|---|---|
| `with_price.tsv` | `ship_day, SKU, postal_code, Site_Code, Channel, shipped_units, avg_our_price, avg_discount_amt` | Full sales history. The price columns must exist but are not used by the model |
| `receipts.tsv` | `receipt_date, site_code, SKU, units_received` | Past deliveries **and planned ones (POs) for the next 28 days** |
| `inventory.tsv` | `date, site_code, SKU, inbound, inventory_start` | Daily stock history. Used only to leave stockout days out of training |

## Set up

You need the AWS CLI, Docker, and permission to use ECR, Lambda, IAM, S3 and Step Functions.
The commands are for bash. Pick your own region and a globally unique bucket name.

```bash
export AWS_REGION=ap-south-1
export ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
export BUCKET=<your-bucket>
export IMAGE=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/demand-forecast
```

**1. Private bucket**

```bash
aws s3api create-bucket --bucket $BUCKET --create-bucket-configuration LocationConstraint=$AWS_REGION
aws s3api put-public-access-block --bucket $BUCKET --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
for f in with_price receipts inventory; do aws s3 cp data/client/$f.tsv s3://$BUCKET/input/; done
```

(In `us-east-1`, leave out `--create-bucket-configuration`.)

**2. Image.** `.dockerignore` lets in only the files the image needs, so client data cannot end up in it.

```bash
aws ecr create-repository --repository-name demand-forecast
aws ecr get-login-password | docker login --username AWS --password-stdin ${IMAGE%%/*}
docker build --platform linux/amd64 --provenance=false -f deploy/Dockerfile -t $IMAGE:v1 .
docker push $IMAGE:v1
```

**3. Lambda role**, limited to this bucket

```bash
aws iam create-role --role-name demand-forecast-lambda --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name demand-forecast-lambda \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam put-role-policy --role-name demand-forecast-lambda --policy-name bucket --policy-document \
  '{"Version":"2012-10-17","Statement":[
    {"Effect":"Allow","Action":"s3:GetObject","Resource":["arn:aws:s3:::'$BUCKET'/input/*","arn:aws:s3:::'$BUCKET'/forecasts/*"]},
    {"Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::'$BUCKET'/forecasts/*"}]}'
```

**4. Function**

```bash
aws lambda create-function --function-name demand-forecast --package-type Image \
  --code ImageUri=$IMAGE:v1 --role arn:aws:iam::$ACCOUNT:role/demand-forecast-lambda \
  --timeout 900 --memory-size 10240 --ephemeral-storage Size=2048 \
  --environment "Variables={FORECAST_BUCKET=$BUCKET}"
```

The memory setting is this high because Lambda gives CPU in proportion to memory. If the account
rejects 10240, use the highest value it accepts and ask AWS Support to raise the quota.

**5. Test each step**

```bash
run() { aws lambda invoke --function-name demand-forecast --cli-read-timeout 900 \
  --cli-binary-format raw-in-base64-out --payload "$1" out.json && cat out.json; }
run '{"step":"forecast","pipeline":"client"}'     # prints the as_of date
run '{"step":"forecast","pipeline":"demand"}'
run '{"step":"combine","as_of":"<as_of printed above>"}'
aws s3 ls s3://$BUCKET/forecasts/latest/          # 3 CSV files and summary.json
```

**6. Step Functions.** In the console, create a Standard state machine from
`deploy/state_machine.json`, replacing `FUNCTION_ARN` (3 places) with the function's ARN. Let the
console create its role, and check that the role may invoke this function.

**7. Schedule.** In EventBridge Scheduler, add a schedule that starts the state machine after the
daily data upload, for example `cron(0 2 * * ? *)` in time zone `Asia/Kolkata`.

## Connect the website

Keep the bucket private. The website's backend reads `forecasts/latest/summary.json` and the CSV
files with an IAM role that only has `s3:GetObject` on `forecasts/*`, then passes them to the page.
The browser should never get AWS keys. Fields: [FORECAST_FORMAT.md](FORECAST_FORMAT.md).

## Operate

- **Date used.** Without `as_of`, the forecast starts after the last `ship_day` in the sales file. If
  the latest days had no sales at all, pass `as_of` explicitly.
- **Failures.** The model's log is in CloudWatch under `/aws/lambda/demand-forecast`. A failed run does
  not reach `latest/`, so the website keeps the previous forecast. Add an alarm on failed Step
  Functions executions, otherwise nobody notices.
- **Planned deliveries.** Look for `units planned in the 28-day horizon` in the client log. A
  `WARNING` there means `receipts.tsv` has no future rows and the day and week views will be off.
- **New version.** Push a new tag, then
  `aws lambda update-function-code --function-name demand-forecast --image-uri $IMAGE:v2`.
