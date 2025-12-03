const { PrismaClient } = require("@prisma/client");
const bcrypt = require("bcryptjs");

const prisma = new PrismaClient();

async function main() {
  console.log("Seeding database for OrgND...");
  const org = await prisma.organization.create({
    data: {
      name: "Acme Corp",
      domain: "acme.com",
    },
  });

  const adminPassword = await bcrypt.hash("password123", 10);
  const admin = await prisma.user.create({
    data: {
      name: "Alice Admin",
      email: "alice@acme.com",
      passwordHash: adminPassword,
      role: "admin",
      organizationId: org.id,
    },
  });

  const employees = await prisma.$transaction([
    prisma.employee.create({
      data: {
        externalId: "E001",
        name: "Bob Manager",
        email: "bob@acme.com",
        roleTitle: "Engineering Manager",
        department: "Engineering",
        location: "New York",
        hireDate: new Date("2020-01-10"),
        organizationId: org.id,
      },
    }),
    prisma.employee.create({
      data: {
        externalId: "E002",
        name: "Carol Engineer",
        email: "carol@acme.com",
        roleTitle: "Senior Engineer",
        department: "Engineering",
        location: "New York",
        hireDate: new Date("2021-03-15"),
        organizationId: org.id,
      },
    }),
    prisma.employee.create({
      data: {
        externalId: "E003",
        name: "Dave Engineer",
        email: "dave@acme.com",
        roleTitle: "Engineer",
        department: "Engineering",
        location: "Remote",
        hireDate: new Date("2022-07-01"),
        organizationId: org.id,
      },
    }),
    prisma.employee.create({
      data: {
        externalId: "E004",
        name: "Eve PM",
        email: "eve@acme.com",
        roleTitle: "Product Manager",
        department: "Product",
        location: "Boston",
        hireDate: new Date("2019-09-01"),
        organizationId: org.id,
      },
    }),
  ]);

  await prisma.employee.update({ where: { id: employees[1].id }, data: { managerId: employees[0].id } });
  await prisma.employee.update({ where: { id: employees[2].id }, data: { managerId: employees[0].id } });
  await prisma.employee.update({ where: { id: employees[3].id }, data: { managerId: employees[0].id } });

  await prisma.interaction.createMany({
    data: [
      { fromEmployeeId: employees[0].id, toEmployeeId: employees[1].id, interactionCount: 20, organizationId: org.id },
      { fromEmployeeId: employees[1].id, toEmployeeId: employees[0].id, interactionCount: 18, organizationId: org.id },
      { fromEmployeeId: employees[1].id, toEmployeeId: employees[2].id, interactionCount: 12, organizationId: org.id },
      { fromEmployeeId: employees[2].id, toEmployeeId: employees[1].id, interactionCount: 10, organizationId: org.id },
      { fromEmployeeId: employees[3].id, toEmployeeId: employees[0].id, interactionCount: 8, organizationId: org.id },
      { fromEmployeeId: employees[0].id, toEmployeeId: employees[3].id, interactionCount: 9, organizationId: org.id },
    ],
  });

  console.log("Seed complete. Admin login: alice@acme.com / password123");
}

main()
  .catch((err) => {
    console.error(err);
    process.exit(1);
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
