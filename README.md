# OrgND (Organizational Network Digital-twin)

OrgND is a multi-tenant SaaS starter that ingests HR + collaboration data, computes organizational network metrics and churn risk, and lets admins simulate manager reassignment scenarios before rolling out changes.

## Tech Stack
- Next.js 14 (App Router, TypeScript)
- Tailwind CSS
- NextAuth.js (Credentials + Google)
- Prisma + PostgreSQL
- react-force-graph & Recharts for visualizations

## Features
- Multi-tenant data isolation scoped by `organizationId` with admin/viewer roles.
- CSV ingestion for employees (HR) and interactions (collaboration) with server-side validation.
- Baseline graph metrics: degree centrality, approximate betweenness, interaction load, churn risk scores.
- Scenario simulation for manager reassignments with adjusted interactions and recalculated metrics.
- Dashboard with churn risk summaries, data upload workspace, network graph, and scenario comparison views.

## Getting Started
1. **Install dependencies**
   ```bash
   npm install
   ```
2. **Environment**
   Copy `.env.example` to `.env` and populate `DATABASE_URL`, `NEXTAUTH_SECRET`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`.
3. **Database**
   ```bash
   npx prisma migrate dev
   npm run prisma:seed  # optional sample org + data
   ```
4. **Run**
   ```bash
   npm run dev
   ```

## Deployment
- Deploy the Next.js app to Vercel and point `DATABASE_URL` at a managed PostgreSQL instance (Neon/Supabase/Render).
- Set environment variables in your hosting provider.
- Ensure `NEXTAUTH_URL` matches the deployed domain.

## CSV Formats
- **Employees**: `employee_external_id,name,email,role_title,department,manager_external_id,hire_date,location`
- **Interactions**: `from_employee_external_id,to_employee_external_id,interaction_count`

## Scripts
- `npm run dev` – start development server
- `npm run build` – production build
- `npm run prisma:migrate` – run Prisma migrations
- `npm run prisma:seed` – seed sample data
