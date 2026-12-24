import fs from "fs";
import path from "path";
import crypto from "crypto";
import { Clinic, LeadRecord, LeadStatus, SimulationRecord } from "./types";

interface StoreState {
  clinics: Clinic[];
  simulations: SimulationRecord[];
  leads: LeadRecord[];
}

const DATA_DIR = path.join(process.cwd(), "data");
const STORE_PATH = path.join(DATA_DIR, "store.json");

const SEED_CLINICS: Clinic[] = [
  {
    id: "cln_bright_smile",
    slug: "bright-smile-dental",
    name: "Ivora Dental Studio",
    tagline: "Implant & AI Cosmetic Smile Simulation Studio",
    primaryColor: "#2347E8",
    whatsappNumber: "212600000000",
    city: "Casablanca",
    createdAt: new Date().toISOString(),
  },
  {
    id: "cln_casa_esthetics",
    slug: "casa-dental-esthetics",
    name: "Ivora Esthetics Rabat",
    tagline: "Digital Porcelain Veneers, Aligners & Enamel Studio",
    primaryColor: "#2347E8",
    whatsappNumber: "212611223344",
    city: "Rabat",
    createdAt: new Date().toISOString(),
  },
];

function readStore(): StoreState {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
  if (!fs.existsSync(STORE_PATH)) {
    const initial: StoreState = {
      clinics: SEED_CLINICS,
      simulations: [],
      leads: [],
    };
    fs.writeFileSync(STORE_PATH, JSON.stringify(initial, null, 2), "utf-8");
    return initial;
  }
  try {
    const raw = fs.readFileSync(STORE_PATH, "utf-8");
    const parsed = JSON.parse(raw) as StoreState;
    if (!parsed.clinics || parsed.clinics.length === 0) {
      parsed.clinics = SEED_CLINICS;
    }
    return parsed;
  } catch {
    return { clinics: SEED_CLINICS, simulations: [], leads: [] };
  }
}

function writeStore(state: StoreState): void {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
  fs.writeFileSync(STORE_PATH, JSON.stringify(state, null, 2), "utf-8");
}

export function listClinics(): Clinic[] {
  return readStore().clinics;
}

export function getClinicBySlug(slug: string): Clinic | undefined {
  const store = readStore();
  return store.clinics.find((c) => c.slug.toLowerCase() === slug.toLowerCase());
}

export function recordSimulation(
  input: Omit<SimulationRecord, "createdAt">
): SimulationRecord {
  const store = readStore();
  const entry: SimulationRecord = {
    ...input,
    createdAt: new Date().toISOString(),
  };
  store.simulations.unshift(entry);
  writeStore(store);
  return entry;
}

export function listSimulations(clinicSlug?: string): SimulationRecord[] {
  const store = readStore();
  if (!clinicSlug) return store.simulations;
  return store.simulations.filter((s) => s.clinicSlug === clinicSlug);
}

export function createLead(
  input: Omit<LeadRecord, "id" | "status" | "createdAt">
): LeadRecord {
  const store = readStore();
  const lead: LeadRecord = {
    ...input,
    id: `lead_${crypto.randomBytes(5).toString("hex")}`,
    status: "NEW",
    createdAt: new Date().toISOString(),
  };
  store.leads.unshift(lead);
  writeStore(store);
  return lead;
}

export function listLeads(clinicSlug?: string): LeadRecord[] {
  const store = readStore();
  if (!clinicSlug) return store.leads;
  return store.leads.filter((l) => l.clinicSlug === clinicSlug);
}

export function updateLeadStatus(leadId: string, status: LeadStatus): LeadRecord | null {
  const store = readStore();
  const target = store.leads.find((l) => l.id === leadId);
  if (!target) return null;
  target.status = status;
  writeStore(store);
  return target;
}
