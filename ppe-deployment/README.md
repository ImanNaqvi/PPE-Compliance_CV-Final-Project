# Project: PPE Compliance

**Iman Fatima**

## Overview

An end to end computer vision system for automated PPE compliance monitoring using YOLOv8, spatial reasoning, and a Dockerized FastAPI microservice.

The system detects workers and PPE items (helmet, safety vest, glasses, gloves, shoes), evaluates compliance per worker, and returns structured JSON outputs suitable for operational safety monitoring.

---

## Quick Start

Follow the steps below to run the system locally.

---

## Install Docker

If Docker is not installed:

macOS / Windows:  
Download and install Docker Desktop  
https://www.docker.com/products/docker-desktop/


## Run the API with Docker

Run

docker run -p 8080:8080 ppe-api:latest

If successful, you should see:
Application startup complete.
Uvicorn running on http://0.0.0.0:8080

## Test the System

Open a new terminal and run:

python test.py testImages/testImage5.jpg


