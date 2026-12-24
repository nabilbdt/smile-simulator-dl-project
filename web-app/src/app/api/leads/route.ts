import { NextRequest, NextResponse } from "next/server";
import {
  createLead,
  getClinicBySlug,
  listClinics,
  listLeads,
  listSimulations,
  updateLeadStatus,
} from "@/lib/store";
import { LeadStatus, TreatmentType } from "@/lib/types";

export async function GET(req: NextRequest) {
  const clinicSlug = req.nextUrl.searchParams.get("clinicSlug") || undefined;
  const leads = listLeads(clinicSlug);
  const simulations = listSimulations(clinicSlug);
  return NextResponse.json({ leads, simulations });
}

export async function POST(req: NextRequest) {
  try {
    const body = await req.json();
    const {
      clinicSlug,
      simulationId,
      patientName,
      patientPhone,
      interestedTreatment,
      beforeImageUrl,
      afterImageUrl,
      consentGiven,
    } = body;

    if (!patientName?.trim() || !patientPhone?.trim()) {
      return NextResponse.json(
        { error: "Patient name and WhatsApp/phone number are required." },
        { status: 400 }
      );
    }

    const clinic = getClinicBySlug(clinicSlug || "") || listClinics()[0];
    const treatment = (interestedTreatment as TreatmentType) || "whitening";

    const lead = createLead({
      clinicId: clinic.id,
      clinicSlug: clinic.slug,
      simulationId,
      patientName: patientName.trim(),
      patientPhone: patientPhone.trim(),
      interestedTreatment: treatment,
      beforeImageUrl,
      afterImageUrl,
      consentGiven: Boolean(consentGiven),
    });

    const waText = encodeURIComponent(
      `Hello ${clinic.name}! Hi, I'm ${lead.patientName}. I just previewed my AI ${treatment.toUpperCase()} smile simulation and would love to book a consultation.`
    );
    const cleanNumber = clinic.whatsappNumber.replace(/[^0-9]/g, "");
    const whatsappUrl = `https://wa.me/${cleanNumber}?text=${waText}`;

    return NextResponse.json({ lead, whatsappUrl }, { status: 201 });
  } catch (err) {
    return NextResponse.json(
      { error: "Invalid lead submission payload", detail: String(err) },
      { status: 400 }
    );
  }
}

export async function PATCH(req: NextRequest) {
  const body = await req.json();
  const { leadId, status } = body as { leadId?: string; status?: LeadStatus };
  if (!leadId || !status) {
    return NextResponse.json({ error: "leadId and status are required" }, { status: 400 });
  }
  const updated = updateLeadStatus(leadId, status);
  if (!updated) {
    return NextResponse.json({ error: "Lead not found" }, { status: 404 });
  }
  return NextResponse.json({ lead: updated });
}
