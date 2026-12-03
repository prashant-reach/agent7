# Monitoring parity with what Railway provided "for free" — flagged
# explicitly during architect review as missing from the original plan.
# An empty SNS topic is created so alarms have somewhere to fire; subscribe
# an operator email/Slack webhook to it after the first apply (not hardcoded
# here — no email address was specified for this stack).

resource "aws_sns_topic" "alerts" {
  name = "${local.name}-alerts"
}

# Fires when fewer tasks are running than desired — catches crash loops,
# failed deploys, and tasks stuck failing their health check long enough
# that ECS stops counting them as RUNNING.
resource "aws_cloudwatch_metric_alarm" "running_task_count" {
  alarm_name          = "${local.name}-running-task-count-low"
  comparison_operator = "LessThanThreshold"
  evaluation_periods  = 2
  period              = 60
  namespace           = "ECS/ContainerInsights"
  metric_name         = "RunningTaskCount"
  statistic           = "Average"
  threshold           = var.desired_count
  alarm_description   = "agent7 has fewer running tasks than desired - likely a crash loop or failed health check"
  dimensions = {
    ClusterName = aws_ecs_cluster.main.name
    ServiceName = aws_ecs_service.app.name
  }
  alarm_actions      = [aws_sns_topic.alerts.arn]
  ok_actions         = [aws_sns_topic.alerts.arn]
  treat_missing_data = "breaching" # no data reporting is itself a bad sign here
}
