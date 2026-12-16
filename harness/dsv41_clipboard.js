// Read macOS pasteboard items in order, returning one representation per item.
ObjC.import('AppKit')

function readItem(item) {
    const uri = item.stringForType('public.file-url')
    if (!uri.isNil()) {
        const url = $.NSURL.URLWithString(uri)
        if (!url.isNil() && url.isFileURL && !url.path.isNil()) {
            return {path: ObjC.unwrap(url.path)}
        }
    }
    for (const type of ['public.png', 'public.jpeg', 'public.tiff']) {
        let data = item.dataForType(type)
        if (data.isNil() || !data.length) continue
        if (type === 'public.tiff') {
            const rep = $.NSBitmapImageRep.imageRepWithData(data)
            if (rep.isNil()) continue
            data = rep.representationUsingTypeProperties($.NSBitmapImageFileTypePNG, $({}))
            if (data.isNil() || !data.length) continue
        }
        return {
            type: 'image',
            mimeType: type === 'public.jpeg' ? 'image/jpeg' : 'image/png',
            data: ObjC.unwrap(data.base64EncodedStringWithOptions(0))
        }
    }
    const text = item.stringForType('public.utf8-plain-text')
    return text.isNil() ? null : {text: ObjC.unwrap(text)}
}

function readItems(pb) {
    const items = pb.pasteboardItems
    const result = []
    for (let i = 0; i < items.count; i++) {
        const value = readItem(items.objectAtIndex(i))
        if (value) result.push(value)
    }
    return JSON.stringify(result)
}

function run(argv) {
    const pb = argv.length ? $.NSPasteboard.pasteboardWithName(argv[0]) : $.NSPasteboard.generalPasteboard
    return readItems(pb)
}
