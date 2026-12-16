terraform {
  required_version = ">= 1.6"
  required_providers {
    helm = {
      source  = "hashicorp/helm"
      version = "2.17.0"
    }
  }
}

variable "kubeconfig" {
  type = string
}
variable "context" {
  type = string
}
variable "image" {
  type    = string
  default = "forge:local"
}
variable "gateway" {
  type    = bool
  default = false
}

provider "helm" {
  kubernetes {
    config_path    = var.kubeconfig
    config_context = var.context
  }
}

resource "helm_release" "forge" {
  name             = "forge"
  chart            = "${path.module}/../helm/forge"
  namespace        = "forge"
  create_namespace = true
  atomic           = true
  wait             = true
  timeout          = 300
  values           = [yamlencode({ image = var.image, gateway = var.gateway })]
}
