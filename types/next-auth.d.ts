import NextAuth, { DefaultSession } from "next-auth";

declare module "next-auth" {
  interface Session {
    user?: DefaultSession["user"] & {
      id: string;
      role: string;
      organizationId: string;
    };
  }

  interface User {
    role: string;
    organizationId: string;
  }
}
