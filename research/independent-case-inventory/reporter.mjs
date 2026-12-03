/** Research only: serialize the native event stream without loading fixture modules. */
export default async function* reporter(events) {
  for await (const event of events) {
    yield JSON.stringify(event, (key, value) => value instanceof Error
      ? { message: value.message, code: value.code, failureType: value.failureType }
      : value) + '\n';
  }
}
