# Kubernetes pod restarts

## Identify the affected workload

Start by identifying the namespace, pod and container. Use
`kubectl get pods -n <namespace>` to inspect the pod status and restart
count. A high restart count indicates that a container has restarted,
but it does not identify the underlying cause.

## Inspect events and container state

Use `kubectl describe pod <pod> -n <namespace>` to review the pod events,
container states and the last termination reason. An OOMKilled reason
can indicate that a container exceeded its memory limit. Check resource
requests, limits and workload memory consumption before changing them.

## Review application logs

Use `kubectl logs <pod> -n <namespace> -c <container> --previous` to
inspect logs from the previous instance of a restarted container, if
those logs are available. Compare them with the current logs and the
pod events to understand when and why the failure occurred.

## Check configuration and probes

Review recent deployments, environment configuration, dependencies and
liveness or startup probe settings. A failing liveness probe can cause
container restarts. A readiness probe failure normally removes a pod
from eligible Service traffic rather than restarting the container.
Collect evidence before applying changes or restarting the workload.
