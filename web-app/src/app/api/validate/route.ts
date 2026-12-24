import { NextRequest, NextResponse } from "next/server";

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || "http://127.0.0.1:8000";

export async function POST(req: NextRequest) {
  try {
    const incoming = await req.formData();
    const image = incoming.get("image");
    if (!image || !(image instanceof Blob)) {
      return NextResponse.json({ error: "Missing selfie image file" }, { status: 400 });
    }

    const upstreamForm = new FormData();
    upstreamForm.append("image", image, "selfie.jpg");

    const resp = await fetch(`${AI_SERVICE_URL}/api/v1/validate`, {
      method: "POST",
      body: upstreamForm,
    });

    const data = await resp.json();
    return NextResponse.json(data, { status: resp.status });
  } catch (err) {
    return NextResponse.json(
      {
        valid: false,
        code: "SERVICE_UNAVAILABLE",
        message:
          "AI validation service is starting up or unreachable. Make sure ai-service is running on port 8000.",
        detail: String(err),
      },
      { status: 503 }
    );
  }
}
