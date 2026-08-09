{{/*
Render a pinned image reference. When .digest is set, emits repo@sha256:...
ignoring .tag (digest is immutable; tag is for human readability only).
When .digest is absent, falls back to repo:tag.
Usage: {{ include "autosre.image" .Values.images.vllm }}
*/}}
{{- define "autosre.image" -}}
{{- if .digest -}}
{{ .repository }}@{{ .digest }}
{{- else -}}
{{ .repository }}:{{ .tag }}
{{- end -}}
{{- end }}

{{/*
Expand the name of the chart.
*/}}
{{- define "autosre.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "autosre.fullname" -}}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "autosre.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/* Common labels */}}
{{- define "autosre.labels" -}}
helm.sh/chart: {{ include "autosre.chart" . }}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/* vllm-local */}}
{{- define "autosre.vllm.name" -}}{{ .Release.Name }}-vllm-local{{- end }}
{{- define "autosre.vllm.labels" -}}
{{ include "autosre.labels" . }}
app.kubernetes.io/component: vllm-local
{{- end }}
{{- define "autosre.vllm.selectorLabels" -}}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: vllm-local
{{- end }}

{{/* browser */}}
{{- define "autosre.browser.name" -}}{{ .Release.Name }}-browser{{- end }}
{{- define "autosre.browser.labels" -}}
{{ include "autosre.labels" . }}
app.kubernetes.io/component: browser
{{- end }}
{{- define "autosre.browser.selectorLabels" -}}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: browser
{{- end }}

{{/* autosre-proxy */}}
{{- define "autosre.proxy.name" -}}{{ .Release.Name }}-proxy{{- end }}
{{- define "autosre.proxy.labels" -}}
{{ include "autosre.labels" . }}
app.kubernetes.io/component: proxy
{{- end }}
{{- define "autosre.proxy.selectorLabels" -}}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: proxy
{{- end }}

{{/* codex-proxy */}}
{{- define "autosre.codexProxy.name" -}}{{ .Release.Name }}-codex-proxy{{- end }}
{{- define "autosre.codexProxy.labels" -}}
{{ include "autosre.labels" . }}
app.kubernetes.io/component: codex-proxy
{{- end }}
{{- define "autosre.codexProxy.selectorLabels" -}}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: codex-proxy
{{- end }}

{{/* dropbox - proxy + filebrowser sidecar in a single Deployment */}}
{{- define "autosre.dropbox.name" -}}{{ .Release.Name }}-dropbox{{- end }}
{{- define "autosre.dropbox.labels" -}}
{{ include "autosre.labels" . }}
app.kubernetes.io/component: dropbox
{{- end }}
{{- define "autosre.dropbox.selectorLabels" -}}
app.kubernetes.io/name: {{ include "autosre.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/component: dropbox
{{- end }}
