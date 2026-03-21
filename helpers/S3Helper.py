import os
import boto3
import logging
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)


class S3Helper:
    """Helper class for AWS S3 operations"""

    def __init__(self):
        """Initialize S3 client with credentials from environment variables"""
        logger.info("Initializing S3 client")

        try:
            self._client = boto3.client(
                "s3",
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                config=Config(
                    signature_version="s3v4",
                    s3={"addressing_style": "virtual"},
                    connect_timeout=5,
                    read_timeout=30,
                    retries={"max_attempts": 3, "mode": "standard"},
                ),
            )
            logger.info("S3 client initialized successfully")
        except Exception as e:
            logger.exception("Failed to initialize S3 client")
            raise RuntimeError(f"S3 client initialization failed: {str(e)}")

    def get_presigned_url(self, bucket, s3_key, expires_in=3600):
        """
        Generate a presigned URL for an S3 object

        Args:
            bucket (str): S3 bucket name
            s3_key (str): Object key in the bucket
            expires_in (int): URL expiration time in seconds (default: 3600)

        Returns:
            str: Presigned URL

        Raises:
            ValueError: If bucket or s3_key is empty
            Exception: If URL generation fails
        """
        try:
            if not bucket or not s3_key:
                raise ValueError("Bucket and s3_key are required")

            logger.info(f"Generating presigned URL for s3://{bucket}/{s3_key}")

            url = self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": s3_key},
                ExpiresIn=expires_in,
            )

            logger.debug(f"Presigned URL generated successfully, expires in {expires_in}s")
            return url

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            raise
        except (BotoCoreError, ClientError) as e:
            logger.exception("Failed to generate presigned URL")
            raise Exception(f"Failed to generate presigned URL: {str(e)}")
        except Exception as e:
            logger.exception("Unexpected error generating presigned URL")
            raise

    def download_file(self, bucket, s3_key, local_path=None):
        """
        Download a file from S3 to local filesystem

        Args:
            bucket (str): S3 bucket name
            s3_key (str): Object key in the bucket
            local_path (str, optional): Local file path. If None, uses the object's filename

        Returns:
            dict: {"success": bool, "local_path": str, "error": str (optional)}
        """
        try:
            if not bucket or not s3_key:
                raise ValueError("Bucket and s3_key are required")

            if local_path is None:
                local_path = os.path.basename(s3_key)

            logger.info(f"Downloading s3://{bucket}/{s3_key} to {local_path}")

            self._client.download_file(bucket, s3_key, local_path)

            logger.info(f"File downloaded successfully to {local_path}")
            return {"success": True, "local_path": local_path}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except (BotoCoreError, ClientError) as e:
            logger.exception("Failed to download file from S3")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error downloading file")
            return {"success": False, "error": str(e)}

    def upload_file(self, local_path, bucket, s3_key=None):
        """
        Upload a file to S3

        Args:
            local_path (str): Local file path
            bucket (str): S3 bucket name
            s3_key (str, optional): Object key in the bucket. If None, uses the filename

        Returns:
            dict: {"success": bool, "s3_key": str, "error": str (optional)}
        """
        try:
            if not local_path or not bucket:
                raise ValueError("Local path and bucket are required")

            if not os.path.exists(local_path):
                raise FileNotFoundError(f"Local file not found: {local_path}")

            if s3_key is None:
                s3_key = os.path.basename(local_path)

            logger.info(f"Uploading {local_path} to s3://{bucket}/{s3_key}")

            self._client.upload_file(local_path, bucket, s3_key)

            logger.info(f"File uploaded successfully to s3://{bucket}/{s3_key}")
            return {"success": True, "s3_key": s3_key}

        except (ValueError, FileNotFoundError) as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except (BotoCoreError, ClientError) as e:
            logger.exception("Failed to upload file to S3")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error uploading file")
            return {"success": False, "error": str(e)}

    def delete_file(self, bucket, s3_key):
        """
        Delete a file from S3

        Args:
            bucket (str): S3 bucket name
            s3_key (str): Object key in the bucket

        Returns:
            dict: {"success": bool, "error": str (optional)}
        """
        try:
            if not bucket or not s3_key:
                raise ValueError("Bucket and s3_key are required")

            logger.info(f"Deleting s3://{bucket}/{s3_key}")

            self._client.delete_object(Bucket=bucket, Key=s3_key)

            logger.info(f"File deleted successfully from s3://{bucket}/{s3_key}")
            return {"success": True}

        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except (BotoCoreError, ClientError) as e:
            logger.exception("Failed to delete file from S3")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error deleting file")
            return {"success": False, "error": str(e)}

    def check_file_exists(self, bucket, s3_key):
        """
        Check if a file exists in S3

        Args:
            bucket (str): S3 bucket name
            s3_key (str): Object key in the bucket

        Returns:
            dict: {"success": bool, "exists": bool, "error": str (optional)}
        """
        try:
            if not bucket or not s3_key:
                raise ValueError("Bucket and s3_key are required")

            logger.debug(f"Checking if s3://{bucket}/{s3_key} exists")

            self._client.head_object(Bucket=bucket, Key=s3_key)

            logger.debug(f"File exists: s3://{bucket}/{s3_key}")
            return {"success": True, "exists": True}

        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                logger.debug(f"File does not exist: s3://{bucket}/{s3_key}")
                return {"success": True, "exists": False}
            else:
                logger.exception("Error checking file existence")
                return {"success": False, "error": str(e)}
        except ValueError as e:
            logger.error(f"Invalid parameters: {str(e)}")
            return {"success": False, "error": str(e)}
        except Exception as e:
            logger.exception("Unexpected error checking file existence")
            return {"success": False, "error": str(e)}
