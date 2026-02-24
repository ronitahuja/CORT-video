import os
import boto3
import dotenv
from botocore.config import Config

dotenv.load_dotenv()

class S3Helper:
    _client = boto3.client(
        "s3",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION"),
        config=Config(
            signature_version='s3v4',
            s3={'addressing_style': 'virtual'}
        )
    )

    @staticmethod
    def get_presigned_url(bucket, s3_key, expires_in=3600):
        return S3Helper._client.generate_presigned_url(
            "get_object", 
            {"Bucket": bucket, "Key": s3_key}, 
            ExpiresIn=expires_in
        )

    @staticmethod
    def download_file(bucket, s3_key, local_path=None):
        if local_path is None:
            local_path = s3_key.split("/")[-1]
        S3Helper._client.download_file(bucket, s3_key, local_path)
        return local_path