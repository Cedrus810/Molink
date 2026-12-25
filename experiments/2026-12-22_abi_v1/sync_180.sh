#!/bin/bash
# 让 180 重新读到 host-a 刚改的文件(NFS 属性缓存):直读后与 stdin 的 md5 清单核对。用法:md5sum FILES | ssh <gpu-host-a> bash sync_180.sh
cd ${MOLINK_ROOT:-$HOME/molink}; rc=0
while read -r sum f; do
  dd if="$f" iflag=direct of=/dev/null bs=1M status=none
  for k in 1 2 3; do got=$(md5sum "$f" | cut -d' ' -f1); [[ $got == "$sum" ]] && break; ls "$(dirname "$f")" > /dev/null; sleep 2; done
  [[ $got == "$sum" ]] || { echo "STALE $f"; rc=1; }
done
exit $rc
