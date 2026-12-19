# Encryption and Data Protection Policy

## 1. Data at Rest
All customer data stored in databases, object storage and backups is encrypted at rest using AES-256. Encryption keys are managed in a cloud key management service and rotated annually.

## 2. Data in Transit
All data transmitted over public networks is encrypted using TLS 1.2 or higher. Legacy protocols such as SSL and TLS 1.0/1.1 are disabled. Internal service-to-service traffic uses mutual TLS.

## 3. Data Retention and Deletion
Customer data is retained for the duration of the contract and deleted within 30 days of contract termination upon request. Deletion from backups completes within 90 days.
