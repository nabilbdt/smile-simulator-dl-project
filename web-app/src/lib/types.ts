export type TreatmentType = "whitening" | "aligners" | "veneers";

export interface Clinic {
  id: string;
  slug: string;
  name: string;
  tagline: string;
  primaryColor: string;
  whatsappNumber: string;
  city: string;
  createdAt: string;
}

export interface SimulationRecord {
  id: string;
  clinicId: string;
  clinicSlug: string;
  treatment: TreatmentType;
  backendUsed: string;
  beforeImageUrl: string;
  afterImageUrl: string;
  maskDebugUrl?: string | null;
  latencyMs: number;
  createdAt: string;
}

export type LeadStatus = "NEW" | "CONTACTED" | "BOOKED";

export interface LeadRecord {
  id: string;
  clinicId: string;
  clinicSlug: string;
  simulationId?: string;
  patientName: string;
  patientPhone: string;
  interestedTreatment: TreatmentType;
  beforeImageUrl?: string;
  afterImageUrl?: string;
  consentGiven: boolean;
  status: LeadStatus;
  createdAt: string;
}

export interface FaceMetrics {
  face_count: number;
  face_width_ratio: number;
  yaw_deg: number;
  pitch_deg: number;
  roll_deg: number;
  brightness_l: number;
  sharpness_laplacian: number;
  mouth_aspect_ratio: number;
  inner_mouth_height_px: number;
  tooth_pixel_ratio: number;
}

export interface ValidationResult {
  valid: boolean;
  code: string;
  message: string;
  metrics: FaceMetrics;
  latency_ms?: number;
}

export interface SimulationApiResponse {
  simulation_id: string;
  treatment: TreatmentType;
  backend_used: string;
  before_url: string;
  after_url: string;
  mask_debug_url?: string | null;
  validation: ValidationResult;
  timings: {
    preprocess_ms: number;
    validate_ms: number;
    mask_ms: number;
    inpaint_ms: number;
    composite_ms: number;
    total_ms: number;
  };
}
