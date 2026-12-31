// Import this first: the wording tests know the sample races by name, so they read those whatever
// the build was made from. `build.test.ts` is the one that checks the data of the build.
delete process.env.SITE_DATA;
