import { NextResponse } from "next/server";
import { z } from "zod";
import bcrypt from "bcryptjs";
import { prisma } from "@/lib/prisma";

const signupSchema = z.object({
  organizationName: z.string().min(2),
  domain: z.string().min(2),
  name: z.string().min(2),
  email: z.string().email(),
  password: z.string().min(6),
});

export async function POST(request: Request) {
  const body = await request.json();
  const parsed = signupSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json({ error: parsed.error.flatten() }, { status: 400 });
  }

  const { organizationName, domain, name, email, password } = parsed.data;

  try {
    const existingUser = await prisma.user.findUnique({ where: { email } });
    if (existingUser) {
      return NextResponse.json({ error: "User already exists" }, { status: 409 });
    }

    const org = await prisma.organization.create({
      data: { name: organizationName, domain },
    });

    const passwordHash = await bcrypt.hash(password, 10);
    await prisma.user.create({
      data: {
        name,
        email,
        passwordHash,
        role: "admin",
        organizationId: org.id,
      },
    });

    return NextResponse.json({ message: "Organization and admin created" });
  } catch (error) {
    console.error("Signup error", error);
    return NextResponse.json({ error: "Unable to sign up" }, { status: 500 });
  }
}
