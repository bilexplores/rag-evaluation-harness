# Deployment

## Schedule

Deployments happen during working hours. There is a deployment freeze from Friday 14:00 until Monday 09:00, and during public holidays. Emergency fixes during a freeze need approval from the on-call lead, and the approval is recorded in the change channel.

## Rollout

Every change goes out as a canary to 10% of traffic for 30 minutes before the full rollout. If error rate or latency moves outside the agreed thresholds during the canary, roll back with `deploy rollback <service>` and investigate afterwards.

## Database changes

Database migrations need a change advisory review at least one working day before deployment. Migrations must be backwards compatible for one release so that a rollback does not need a second migration.

## Observability

Dashboards are in Grafana, and alerts are defined in the same repository as the service. Every service must have a latency dashboard and an error-rate alert before it can take production traffic. A service without alerts is treated as not ready for launch.
