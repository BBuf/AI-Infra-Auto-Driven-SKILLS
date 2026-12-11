import AppKit
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Read only explicitly selected WeChat public clipboard types. No private MIME
// decoding and no directory enumeration of or writes beside source files.
struct Failure:Error {let text:String;init(_ s:String){text=s}}
func run()throws {
    guard CommandLine.arguments.count>=5, !CommandLine.arguments[2].isEmpty else {
        throw Failure("bulk-snapshot SELECTIONS/000001 EXPECTED_COUNT|auto GROUP KNOWN_DATE_YYYY-MM-DD [--after CHANGECOUNT] [--text-only]")
    }
    let base=URL(fileURLWithPath:CommandLine.arguments[1]),group=CommandLine.arguments[3],day=CommandLine.arguments[4]
    let textOnly=CommandLine.arguments.dropFirst(5).contains("--text-only")
    let pb=NSPasteboard.general,version=pb.changeCount
    guard NSWorkspace.shared.frontmostApplication?.bundleIdentifier=="com.tencent.xinWeChat",
          let str=pb.string(forType:.string) else {throw Failure("WeChat is not frontmost or no public text")}
    let expression=try NSRegularExpression(pattern:"(?m)^20[0-9]{2}年\\s*[0-9]{1,2}月\\s*[0-9]{1,2}日\\s*[0-9]{1,2}[:：][0-9]{2}\\s*$")
    let dates=expression.matches(in:str,range:NSRange(str.startIndex...,in:str)).map {String(str[Range($0.range,in:str)!]).trimmingCharacters(in:.whitespacesAndNewlines)}
    var boundaries=[String](),lengths=[Int]()
    let rich=NSPasteboard.PasteboardType("com.trolltech.anymime.x-xwechat-multiselect-copy")
    if let r=pb.data(forType:rich),r.first==91,let a=(try? JSONSerialization.jsonObject(with:r)) as? [[String:Any]],
       a.allSatisfy({Set($0.keys)==["text"] && $0["text"] is String}) {
        let entries=a.compactMap{$0["text"] as? String}
        if !entries.isEmpty && entries.joined(separator:"\n\n")==str {
            lengths=entries.map{$0.utf8.count}
            boundaries=entries.map{SHA256.hash(data:Data($0.utf8)).map{String(format:"%02x",$0)}.joined()}
        }
    }
    let claimedCount=Int(CommandLine.arguments[2])
    let count=boundaries.isEmpty ? dates.count : boundaries.count
    guard count>0,count<=100,(CommandLine.arguments[2]=="auto" || claimedCount==count) else {throw Failure("Clipboard date count is outside the selection bounds.")}
    if let i=CommandLine.arguments.firstIndex(of:"--after") {
        guard CommandLine.arguments.indices.contains(i+1),let previous=Int(CommandLine.arguments[i+1]),version>previous else {throw Failure("Clipboard changeCount did not advance from the requested verification point.")}
    }
    let parts=day.split(separator:"-").compactMap{Int($0)}
    guard parts.count==3,dates.contains(where:{ clock in let s=clock.replacingOccurrences(of:" ",with:""); return [String(format:"%d年%d月%d日",parts[0],parts[1],parts[2]),String(format:"%04d年%02d月%02d日",parts[0],parts[1],parts[2])].contains(where:{s.hasPrefix($0)}) }) else {throw Failure("Expected visible endpoint date is absent.")}
    let fm=FileManager.default
    let textURL=base.appendingPathExtension("txt"),jsonURL=base.appendingPathExtension("json")
    guard !fm.fileExists(atPath:textURL.path),!fm.fileExists(atPath:jsonURL.path) else {throw Failure("Selection already exists.")}
    try fm.createDirectory(at:base.deletingLastPathComponent(),withIntermediateDirectories:true,attributes:[.posixPermissions:0o700])
    let stage=base.deletingLastPathComponent().appendingPathComponent(".stage-"+UUID().uuidString,isDirectory:true)
    try fm.createDirectory(at:stage,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
    defer {try? fm.removeItem(at:stage)}
    let assets=base.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("media",isDirectory:true)
    let opts:[NSPasteboard.ReadingOptionKey:Any]=[.urlReadingFileURLsOnly:true]
    let urls=pb.readObjects(forClasses:[NSURL.self],options:opts) as? [URL] ?? []
    var publicFiles=[[String:Any]](),staged=[(URL,URL,String)]()
    for (i,u) in urls.enumerated() where u.isFileURL {
        var d:[String:Any]=["index":i+1,"basename":u.lastPathComponent]
        defer {publicFiles.append(d)}
        guard !textOnly,let attr=try? u.resourceValues(forKeys:[.isRegularFileKey,.fileSizeKey,.isSymbolicLinkKey]),attr.isRegularFile==true,attr.isSymbolicLink != true,let size=attr.fileSize else {d["status"]="not-imported";continue}
        d["bytes"]=size
        guard size>0,size<=80*1024*1024,let src=CGImageSourceCreateWithURL(u as CFURL,nil),
            let type=CGImageSourceGetType(src) as String?,let ext=["public.jpeg":"jpg","public.png":"png","org.webmproject.webp":"webp","com.compuserve.gif":"gif","public.heic":"heic","public.tiff":"tiff"][type] else {d["status"]="not-supported-public-image";continue}
        let original=try Data(contentsOf:u,options:.mappedIfSafe)
        d["originalSha256"]=SHA256.hash(data:original).map{String(format:"%02x",$0)}.joined()
        var data=original
        var suffix=ext
        if !["jpg","png","webp"].contains(ext) {
            guard let frame=CGImageSourceCreateImageAtIndex(src,0,nil) else {d["status"]="unreadable-image";continue}
            let converted=NSMutableData()
            guard let writer=CGImageDestinationCreateWithData(converted,UTType.png.identifier as CFString,1,nil) else {d["status"]="unsupported-preview";continue}
            CGImageDestinationAddImage(writer,frame,nil)
            guard CGImageDestinationFinalize(writer) else {d["status"]="unsupported-preview";continue}
            data=converted as Data;suffix="png";d["previewOnly"]=true;d["frames"]=CGImageSourceGetCount(src)
        }
        let hash=SHA256.hash(data:data).map{String(format:"%02x",$0)}.joined()
        let name=hash+"."+suffix, dest=assets.appendingPathComponent(name)
        if !fm.fileExists(atPath:dest.path) && !staged.contains(where:{$0.1==dest}) {
            let tmp=stage.appendingPathComponent(name);try data.write(to:tmp,options:.withoutOverwriting)
            staged.append((tmp,dest,hash))
        } else if fm.fileExists(atPath:dest.path) {
            let existing=try Data(contentsOf:dest,options:.mappedIfSafe)
            guard SHA256.hash(data:existing).map({String(format:"%02x",$0)}).joined()==hash else {throw Failure("Existing asset mismatch")}
        }
        d["status"]="public-image";d["sha256"]=hash;d["asset"]="media/"+name;d["uti"]=type
    }
    guard version==pb.changeCount else {throw Failure("Clipboard changed during read; retry.")}
    let data=Data(str.utf8)
    let meta:[String:Any]=["entrySha256":boundaries,"entryBytes":lengths,"group":group,"selectedCount":count,"countSource":(claimedCount==nil ? (boundaries.isEmpty ? "clipboard-dates" : "native-entries") : "observed-selection"),"changeCount":version,"knownEndpointDate":day,"sha256":SHA256.hash(data:data).map{String(format:"%02x",$0)}.joined(),"publicFiles":publicFiles]
    let jt=stage.appendingPathComponent("selection.json"),tt=stage.appendingPathComponent("selection.txt")
    try JSONSerialization.data(withJSONObject:meta,options:[.prettyPrinted,.sortedKeys]).write(to:jt)
    try data.write(to:tt)
    if !staged.isEmpty {try fm.createDirectory(at:assets,withIntermediateDirectories:true,attributes:[.posixPermissions:0o700])}
    for (s,d,_) in staged {try fm.moveItem(at:s,to:d)}
    try fm.moveItem(at:tt,to:textURL);try fm.moveItem(at:jt,to:jsonURL)
    print("saved \(count) selected messages, \(publicFiles.count) public file URLs")
}
umask(0o077)
do{try run()}catch{fputs("\(error)\n",stderr);exit(2)}
