import { NextRequest, NextResponse } from "next/server";
import { getClinicBySlug, listClinics, listLeads, listSimulations } from "@/lib/store";

export async function GET(req: NextRequest) {
  const slug = req.nextUrl.searchParams.get("slug");
  if (slug) {
    const clinic = getClinicBySlug(slug);
    if (!clinic) {
      return NextResponse.json({ error: "Clinic not found" }, { status: 404 });
    }
    const sims = listSimulations(clinic.slug);
    const leads = listLeads(clinic.slug);
    return NextResponse.json({
      clinic,
      stats: {
        totalSimulations: sims.length,
        totalLeads: leads.length,
        avgLatencyMs:
          sims.length > 0
            ? Math.round(sims.reduce((acc, s) => acc + s.latencyMs, 0) / sims.length)
            : 0,
      },
    });
  }

  return NextResponse.json({ clinics: listClinics() });
}
