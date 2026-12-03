"""The two independent physical tickets select disjoint signed device books."""
SCIENCE = "ea33ef41804656fd1e2f925025c4460d664ed9fd90a36cfc2be08c0e9117340f"
SOURCE_BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
MODEL_ISSUE = "407c2f81c525f86b145aab6c795e5b0063934b8eb9e5b01496cd4d1321b2bb3c"
FLOOR_NUMBER = 2755
FLOOR_ROW = "b228f6fcade603a961e87db3fdbb1ce62b80eab4b44ada2d1e77dc98f08f3f89"
KINDS = {
    "parity": ("8aea453447687c20a2e69ec79a81c61f34152a20cb9c7c06b4ba5089cab3f895", 12, 2,
               "Public vision projection parity. Up to 12 single-token pixel and projection requests."),
    "refresh": ("eacf350f2442af74e3d9ac2aa11c4ae9cd09bb1cf0076c5c698edb147662adee", 66, 1,
                "Public vision refresh timing. Up to 66 single-token matched-length pixel and text requests."),
}


def ticket(kind):
    book, maximum, images, text = KINDS[kind]
    return dict(kind=kind, tag=f"native-vision-{kind}-b-w01-r03", book=book,
                maximum=maximum, images=images, source_book=SOURCE_BOOK,
                previous=FLOOR_NUMBER, previous_sha=FLOOR_ROW,
                body=text + " Zero updates. Sole launcher Cedar. Ledger writer Claude.")
