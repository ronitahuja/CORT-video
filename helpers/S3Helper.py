import time
import boto3
import dotenv

dotenv.load_dotenv()

class S3Helper:
    @staticmethod
    def get_presigned_url(bucket, s3_key, expires_in=3600):
        s3=boto3.client('s3')
        return s3.generate_presigned_url('get_object',{'Bucket': bucket,'Key': s3_key},ExpiresIn=expires_in)
